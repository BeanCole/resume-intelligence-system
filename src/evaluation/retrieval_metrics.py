"""Retrieval metrics over the labeled QA set (answerable questions with gold sources only).

Unit of relevance: a (resume_id, page) pair from `sources` in qa_gold.jsonl.
For each question we run the *global* retriever (no candidate routing) and de-duplicate the
ranked chunks into ranked (resume_id, page) pairs.
  Recall@K = |gold pairs in top-K pairs| / |gold pairs|, averaged over questions
  MRR      = mean of 1 / rank of the first relevant pair (0 if none in top-MAX_K)
We also report context recall: fraction of gold pairs present in the context actually sent to the
LLM by `ask` (after routing), which is what the answer quality depends on.
Evidence recall is the stricter, chunk-level version: for every (gold page, evidence string) pair, is a chunk
that contains the evidence text among the chunks sent to the LLM? A page can be "retrieved" through the wrong
chunk, which context recall does not notice. The candidate roster is not counted. Evidence that no single
chunk contains (cut by a chunk boundary) counts as a miss and is listed in `evidence_split_by_chunking`.
"""
from __future__ import annotations

from ..retrieve import ranked_pages, retrieve

KS = (1, 3, 5, 10)


def _ws(s: str) -> str:
    return " ".join(str(s).split()).lower()


def _evidence_recall(ix, q: dict, page_text: dict, retrieved: set[str]) -> tuple[float | None, list, list]:
    """Return (recall, missed pairs, pairs that no single chunk contains)."""
    total, missed, split = 0, [], []
    for s in q.get("sources", []):
        rid, page = s["resume_id"], int(s["page"])
        for ev in q.get("evidence", []):
            if _ws(ev) not in _ws(page_text.get((rid, page), "")):
                continue
            total += 1
            holders = {c.chunk_id for c in ix.chunks
                       if c.resume_id == rid and c.page == page and _ws(ev) in _ws(c.text)}
            if not holders:
                split.append([rid, page, ev])
            if not holders & retrieved:
                missed.append([rid, page, ev])
    return ((total - len(missed)) / total if total else None), missed, split


def evaluate_retrieval(ix, qa_gold: list[dict], answers: dict[str, dict] | None = None,
                       page_text: dict[tuple[str, int], str] | None = None) -> tuple[dict, list[dict]]:
    recalls = {k: [] for k in KS}
    rr, ctx_recall, ev_recall, all_split, rows = [], [], [], [], []
    for q in qa_gold:
        gold = {(s["resume_id"], int(s["page"])) for s in q.get("sources", [])}
        if not q.get("answerable", True) or not gold:
            continue
        ranked = ranked_pages(retrieve(ix, q["question"], k=60))[:max(KS)]
        for k in KS:
            recalls[k].append(len(gold & set(ranked[:k])) / len(gold))
        first = next((i + 1 for i, p in enumerate(ranked) if p in gold), None)
        rr.append(1 / first if first else 0.0)
        row = {"id": q["id"], "type": q.get("type"), "gold": sorted(gold), "first_relevant_rank": first,
               "top5": ranked[:5]}
        a = (answers or {}).get(q["id"])
        if a and "_debug" in a:
            ctx = set()
            for cid in a["_debug"]["retrieved"]:
                rid, page = cid.rsplit(":", 2)[0], int(cid.rsplit(":", 2)[1][1:])
                ctx.add((rid, page))
            cr = len(gold & ctx) / len(gold)
            ctx_recall.append(cr)
            row["context_recall"] = round(cr, 3)
            row["route"] = a["_debug"]["route"]
            er, missed, split = _evidence_recall(ix, q, page_text or {}, set(a["_debug"]["retrieved"]))
            if er is not None:
                ev_recall.append(er)
                row["evidence_recall"] = round(er, 3)
                row["evidence_missed"] = missed
                all_split += [[q["id"], *x] for x in split]
        rows.append(row)
    n = len(rr)
    metrics = {
        "n_questions": n,
        **{f"recall@{k}": round(sum(v) / n, 4) if n else None for k, v in recalls.items()},
        "mrr": round(sum(rr) / n, 4) if n else None,
        "context_recall": round(sum(ctx_recall) / len(ctx_recall), 4) if ctx_recall else None,
        "evidence_recall": round(sum(ev_recall) / len(ev_recall), 4) if ev_recall else None,
        "evidence_split_by_chunking": all_split,
    }
    return metrics, rows
