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


def collect_resumes(input_dir: Path) -> list[dict]:
    from .extract import run_extract  # local import: avoids loading the LLM stack when unused
    from .loaders import list_resumes, path_order, resume_id_for

    input_dir = Path(input_dir)
    resumes: dict[str, dict] = {}
    for jf in sorted(input_dir.rglob("*.json"), key=path_order):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(d, dict) and "meta" in d and "name" in d:
            resumes[d.get("resume_id") or jf.stem] = d
    raw = [f for f in list_resumes(input_dir) if resume_id_for(f) not in resumes]
    if raw:
        cache_out = config.WORK_DIR / "extracted"
        known = {}
        if cache_out.exists():
            for jf in cache_out.glob("*.json"):
                known[jf.stem] = jf
        todo = [f for f in raw if resume_id_for(f) not in known]
        if todo:
            print(f"index: {len(todo)} raw resume(s) without extracted JSON -> extracting first")
            run_extract(input_dir, cache_out)   # LLM calls are cached, so re-extracting known files is free
        for f in raw:
            jf = cache_out / f"{resume_id_for(f)}.json"
            if jf.exists():
                resumes[resume_id_for(f)] = json.loads(jf.read_text(encoding="utf-8"))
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
