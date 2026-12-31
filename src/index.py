"""Build and load the search index: chunks + BM25 + dense embeddings (fastembed, local ONNX).

`index --input <dir>` accepts a directory of extracted JSON files, raw resumes, or both.
Raw resumes without an extracted JSON are extracted first (cached), so names and structured
fields are always available for multi-candidate questions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import config
from .chunking import Chunk, chunk_resume
from .normalize import norm_text

STOP = set("a an the of in on at to for and or with by from is are was were be been has have had do does did "
           "what which who whom whose when where how why that this these those it its as about any all their "
           "his her he she they them candidate candidates resume resumes cv please list".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9+#]+", norm_text(text)) if t and t not in STOP]


_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(model_name=config.EMBED_MODEL,
                                  cache_dir=str(config.MODEL_DIR))
    return _embedder


def embed_passages(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    vecs = np.array(list(embedder().passage_embed(texts)), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def embed_query(text: str) -> np.ndarray:
    v = np.array(list(embedder().query_embed([text]))[0], dtype=np.float32)
    return v / np.linalg.norm(v)


def _read_extracted(folder: Path) -> list[dict]:
    from .loaders import path_order

    out = []
    for jf in sorted(folder.rglob("*.json"), key=path_order):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(d, dict) and "meta" in d and "name" in d:
            out.append({**d, "resume_id": d.get("resume_id") or jf.stem})
    return out


def collect_resumes(input_dir: Path) -> list[dict]:
    from .extract import run_extract  # local import: avoids loading the LLM stack when unused
    from .loaders import assign_ids, file_digest, list_resumes

    input_dir = Path(input_dir)
    resumes = {r["resume_id"]: r for r in _read_extracted(input_dir)}
    raw = list_resumes(input_dir)
    if not raw:
        return list(resumes.values())
    # An earlier extraction is reused only for a file with the same CONTENT. The name is not enough: another folder
    # can hold a different resume with the same file name.
    known = {}
    for r in _read_extracted(config.WORK_DIR / "extracted") + list(resumes.values()):
        ok = not any("failed" in w for w in r["meta"].get("warnings", []))
        if ok and r["meta"].get("source_sha256"):
            known[r["meta"]["source_sha256"]] = r
    ids = assign_ids(raw)
    digests = {f: file_digest(f) for f in raw}
    fresh = {}
    if any(d not in known for d in digests.values()):
        print("index: extracting raw resumes first (responses already in cache/ are reused)")
        fresh = {r["resume_id"]: r for r in run_extract(input_dir, config.WORK_DIR / "index_extracted")}
    for f in raw:
        r = known.get(digests[f]) or fresh[ids[f]]
        resumes[ids[f]] = {**r, "resume_id": ids[f]}
    return list(resumes.values())


def profile_of(r: dict) -> dict:
    """Compact structured view of a candidate (no page text) used for roster / multi-candidate prompts."""
    return {k: r.get(k) for k in ("resume_id", "name", "email", "phone", "location", "education",
                                   "experience", "skills", "projects", "certifications")}


def build_index(input_dir: Path, out_dir: Path | None = None, strategy: str | None = None) -> dict:
    out_dir = Path(out_dir or config.INDEX_DIR)
    strategy = strategy or config.CHUNKING
    resumes = collect_resumes(input_dir)
    if not resumes:
        raise SystemExit(f"Nothing to index in {input_dir}")
    chunks: list[Chunk] = []
    for r in resumes:
        chunks.extend(chunk_resume(r, strategy))
    vecs = embed_passages([c.search_text() for c in chunks])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8")
    (out_dir / "profiles.json").write_text(json.dumps([profile_of(r) for r in resumes], ensure_ascii=False), encoding="utf-8")
    np.save(out_dir / "embeddings.npy", vecs)
    info = {"resumes": len(resumes), "chunks": len(chunks), "chunking": strategy, "embed_model": config.EMBED_MODEL}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"index: {info}")
    return info


class Index:
    def __init__(self, index_dir: Path | None = None):
        d = Path(index_dir or config.INDEX_DIR)
        if not (d / "chunks.json").exists():
            raise SystemExit(f"No index in {d}. Run: python run.py index --input <dir>")
        self.chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        self.profiles = json.loads((d / "profiles.json").read_text(encoding="utf-8"))
        self.vecs = np.load(d / "embeddings.npy")
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c.search_text()) for c in self.chunks] or [[""]])
        self.by_id = {c.chunk_id: c for c in self.chunks}
