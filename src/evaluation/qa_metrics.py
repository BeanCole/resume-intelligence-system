"""QA metrics.

answer_correctness  - share of answerable gold questions judged correct by an LLM judge
                      (Gemini, temperature 0, cached). A refusal on an answerable question = incorrect.
answer_token_f1     - deterministic secondary metric: SQuAD-style token F1 vs the reference answer.
citation_precision  - over all citations returned for answerable gold questions: share whose
                      (resume_id, page) is one of the gold sources.
citation_hit_rate   - share of answered answerable questions with >= 1 citation on a gold source.
quote_validity      - share of citations whose quote is a verbatim substring of that page's text. Close to 1 by
                      construction, because the code replaces a quote it cannot find with a real line.
raw_citation_validity- the same idea BEFORE any repair: share of citations written by the LLM that name a chunk
                      it was given AND quote that chunk verbatim (case/whitespace-insensitive).
citation_outcomes   - what the code did with each citation written by the LLM: kept, relocated (found in another
                      chunk of the same resume), substituted (replaced by a merely similar line), dropped.
cited_answer_rate   - share of answered answerable questions with at least one citation.
correct_refusal_rate- share of unanswerable gold questions where the system returned answerable=false.
false_refusal_rate  - share of answerable gold questions where the system refused.
The judge itself is validated against human verdicts in labels/judge_manual.jsonl (see judge.py).
"""
from __future__ import annotations

import re
from collections import Counter

from ..normalize import norm_text
from .judge import judge


def token_f1(pred: str, ref: str) -> float:
    p, r = norm_text(pred).split(), norm_text(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def evaluate_qa(qa_gold: list[dict], answers: dict[str, dict], page_text: dict[tuple[str, int], str],
                chunk_text: dict[str, str] | None = None) -> tuple[dict, list[dict]]:
    rows = []
    n_ans = n_unans = 0
    correct = refused_ans = refused_unans = 0
    f1s, cit_total, cit_ok, hit_q, answered_q, quote_ok = [], 0, 0, 0, 0, 0
    raw_total = raw_ok = cited_q = 0
    outcomes: Counter = Counter()
    by_type: dict[str, list[int]] = {}
    for q in qa_gold:
        a = answers.get(q["id"], {"answer": "", "citations": [], "answerable": False})
        qtype = q.get("type", "unknown")
        row = {"id": q["id"], "type": qtype, "question": q["question"], "reference": q.get("answer"),
               "system_answer": a.get("answer"), "system_answerable": a.get("answerable"),
               "citations": a.get("citations", [])}
        if not q.get("answerable", True):
            n_unans += 1
            ok = not a.get("answerable", True)
            refused_unans += int(ok)
            row["verdict"] = "correct_refusal" if ok else "should_have_refused"
            bt = by_type.setdefault(qtype, [0, 0])
            bt[0] += int(ok)
            bt[1] += 1
            rows.append(row)
            continue
        n_ans += 1
        gold_src = {(s["resume_id"], int(s["page"])) for s in q.get("sources", [])}
        if not a.get("answerable", True):
            refused_ans += 1
            verdict = {"verdict": "incorrect", "reason": "system refused an answerable question"}
        else:
            verdict = judge(q["question"], q.get("answer", ""), a.get("answer", ""))
            answered_q += 1
            hit = False
            for c in a.get("citations", []):
                cit_total += 1
                key = (c.get("resume_id"), int(c.get("page", 0) or 0))
                if key in gold_src:
                    cit_ok += 1
                    hit = True
                src = page_text.get(key, "")
                if c.get("quote") and _ws(c["quote"]) in _ws(src):
                    quote_ok += 1
            hit_q += int(hit)
            cited_q += int(bool(a.get("citations")))
            dbg = a.get("_debug", {})
            bad = []
            for c in dbg.get("raw_citations", []):
                raw_total += 1
                outcomes[c.get("status", "unknown")] += 1
                quote = _ws(c["quote"].strip().strip('"'))
                ok = c["chunk_id"] in dbg.get("retrieved", []) and bool(quote) \
                    and quote in _ws((chunk_text or {}).get(c["chunk_id"], ""))
                raw_ok += int(ok)
                if not ok:
                    bad.append(c)
            row["invalid_raw_citations"] = bad
        is_ok = verdict["verdict"] == "correct"
        correct += int(is_ok)
        f1 = token_f1(a.get("answer", ""), q.get("answer", ""))
        f1s.append(f1)
        row.update({"verdict": verdict["verdict"], "judge_reason": verdict.get("reason"), "token_f1": round(f1, 3),
                    "gold_sources": sorted(gold_src)})
        bt = by_type.setdefault(qtype, [0, 0])
        bt[0] += int(is_ok)
        bt[1] += 1
        rows.append(row)

    def ratio(a, b):
        return round(a / b, 4) if b else None

    metrics = {
        "n_questions": len(qa_gold), "n_answerable": n_ans, "n_unanswerable": n_unans,
        "answer_correctness": ratio(correct, n_ans),
        "answer_token_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "citation_precision": ratio(cit_ok, cit_total),
        "citation_hit_rate": ratio(hit_q, answered_q),
        "quote_validity": ratio(quote_ok, cit_total),
        "raw_citation_validity": ratio(raw_ok, raw_total),
        "citation_outcomes": dict(sorted(outcomes.items())),
        "cited_answer_rate": ratio(cited_q, answered_q),
        "correct_refusal_rate": ratio(refused_unans, n_unans),
        "false_refusal_rate": ratio(refused_ans, n_ans),
        "accuracy_by_question_type": {t: {"correct": c, "total": n, "rate": ratio(c, n)} for t, (c, n) in sorted(by_type.items())},
    }
    return metrics, rows
