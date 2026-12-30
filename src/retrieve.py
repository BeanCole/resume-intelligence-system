"""Retrieval: BM25, dense, or hybrid (Reciprocal Rank Fusion) over chunks, optionally filtered by resume."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .chunking import Chunk
from .index import Index, embed_query, tokenize

RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_sim: float


def retrieve(ix: Index, query: str, k: int | None = None, resume_ids: set[str] | None = None,
             mode: str | None = None) -> list[Hit]:
    k = k or config.TOP_K
    mode = mode or config.RETRIEVAL
    n = len(ix.chunks)
    if n == 0:
        return []
    mask = np.ones(n, dtype=bool)
    if resume_ids:
        mask = np.array([c.resume_id in resume_ids for c in ix.chunks])
    qv = embed_query(query)
    dense = ix.vecs @ qv
    bm = np.asarray(ix.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def ranks(scores):
        order = [i for i in np.argsort(-scores, kind="stable") if mask[i]]
        return {i: r for r, i in enumerate(order)}

    if mode == "dense":
        score = {i: float(dense[i]) for i in range(n) if mask[i]}
    elif mode == "bm25":
        score = {i: float(bm[i]) for i in range(n) if mask[i]}
    else:
        rd, rb = ranks(dense), ranks(bm)
        score = {i: 1 / (RRF_K + rd[i]) + 1 / (RRF_K + rb[i]) for i in rd}
    top = sorted(score, key=lambda i: (-score[i], i))[:k]
    return [Hit(ix.chunks[i], score[i], float(dense[i])) for i in top]


def ranked_pages(hits: list[Hit]) -> list[tuple[str, int]]:
    """Distinct (resume_id, page) in rank order - the unit used for Recall@K / MRR."""
    seen, out = set(), []
    for h in hits:
        key = (h.chunk.resume_id, h.chunk.page)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out
