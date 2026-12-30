"""`run.py eval`: run the full pipeline on the labeled data and compute every reported metric.

Steps (all LLM calls are cached in cache/, so a re-run reproduces the same numbers without API spend):
  1. extract  <data_dir>                 -> <work>/eval/extracted/
  2. index    extracted                  -> <work>/eval/index/
  3. ask      labels/qa_gold.jsonl        -> <work>/eval/answers.jsonl (with routing debug info)
  4. metrics  IE / retrieval / QA / judge validation / cost & latency -> metrics.json
Per-item details for error analysis are written to <work>/eval/details.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .. import config, llm
from ..extract import run_extract
from ..index import Index, build_index
from ..qa import run_ask
from .ie_metrics import evaluate_ie
from .judge import validate_judge
from .qa_metrics import evaluate_qa
from .retrieval_metrics import evaluate_retrieval


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def run_eval(labels_dir: Path, output_path: Path, data_dir: Path | None = None, work_dir: Path | None = None) -> dict:
    labels_dir = Path(labels_dir)
    data_dir = Path(data_dir or config.DATA_DIR)
    work = Path(work_dir or config.WORK_DIR / "eval")
    ie_gold_path, qa_gold_path = labels_dir / "ie_gold.json", labels_dir / "qa_gold.jsonl"
    for p in (ie_gold_path, qa_gold_path):
        if not p.exists():
            raise SystemExit(f"Missing label file: {p}")
    ie_gold = json.loads(ie_gold_path.read_text(encoding="utf-8"))
    qa_gold = _read_jsonl(qa_gold_path)

    timings = {}
    t = time.time()
    print("== eval 1/4: extract")
    preds_list = run_extract(data_dir, work / "extracted")
    timings["extract_s"] = round(time.time() - t, 2)
    ie_stats = llm.STATS.as_dict()

    t = time.time()
    print("== eval 2/4: index")
    build_index(work / "extracted", work / "index")
    timings["index_s"] = round(time.time() - t, 2)

    t = time.time()
    print("== eval 3/4: ask")
    qfile = work / "questions.jsonl"
    qfile.write_text("".join(json.dumps({"id": q["id"], "question": q["question"]}, ensure_ascii=False) + "\n"
                             for q in qa_gold), encoding="utf-8")
    answers = {a["id"]: a for a in run_ask(qfile, work / "answers.jsonl", work / "index", keep_debug=True)}
    timings["ask_s"] = round(time.time() - t, 2)

    print("== eval 4/4: metrics")
    preds = {r["resume_id"]: r for r in preds_list}
    page_text = {(r["resume_id"], p["page"]): p["text"] for r in preds_list for p in r["meta"].get("pages", [])}
    ie_m, ie_err = evaluate_ie(preds, ie_gold)
    ix = Index(work / "index")
    ret_m, ret_rows = evaluate_retrieval(ix, qa_gold, answers, page_text)
    qa_m, qa_rows = evaluate_qa(qa_gold, answers, page_text, {c.chunk_id: c.text for c in ix.chunks})
    judge_m = validate_judge(labels_dir / "judge_manual.jsonl")

    n_res = max(len(preds_list), 1)
    stats = llm.STATS.as_dict()
    metrics = {
        "config": config.variant(),
        "dataset": {
            "n_resumes": len(preds_list),
            "by_file_type": _count(r["meta"].get("file_type", "unknown") for r in preds_list),
            "n_ie_labeled": len(ie_gold), "n_questions": len(qa_gold),
        },
        "information_extraction": ie_m,
        "retrieval": ret_m,
        "qa": qa_m,
        "judge_validation": judge_m or "labels/judge_manual.jsonl missing or empty",
        "cost_latency": {
            "llm": stats,
            "extract_llm_tokens_per_resume": {
                "input": round(ie_stats["input_tokens"] / n_res), "output": round(ie_stats["output_tokens"] / n_res)},
            "estimated_paid_cost_usd_per_30_resumes_extract":
                round(ie_stats["estimated_paid_cost_usd"] / n_res * 30, 4),
            "wall_clock_s_this_run": timings,
            "note": "Token counts and API latency come from the original (uncached) calls stored in cache/. "
                    "Cost is estimated with PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M; on the free tier it is 0.",
        },
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (work / "details.json").write_text(json.dumps(
        {"ie_errors": ie_err, "retrieval": ret_rows, "qa": qa_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(metrics)
    print(f"metrics -> {output_path}; per-item details -> {work / 'details.json'}")
    return metrics


def _count(it) -> dict:
    out: dict = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


def _print_summary(m: dict):
    ie, r, q = m["information_extraction"], m["retrieval"], m["qa"]
    print("\n---------------- summary ----------------")
    print(f"IE   micro F1={ie['micro']['f1']}  macro F1={ie['macro_f1']}")
    for f, v in ie["per_field"].items():
        print(f"     {f:15s} P={v['precision']}  R={v['recall']}  F1={v['f1']}")
    print(f"RET  R@1={r['recall@1']} R@3={r['recall@3']} R@5={r['recall@5']} MRR={r['mrr']} ctx_recall={r['context_recall']}")
    print(f"QA   correct={q['answer_correctness']} tokF1={q['answer_token_f1']} cite_prec={q['citation_precision']} "
          f"cite_hit={q['citation_hit_rate']} refusal={q['correct_refusal_rate']} false_refusal={q['false_refusal_rate']}")
    jv = m["judge_validation"]
    if isinstance(jv, dict):
        print(f"JUDGE agreement={jv['agreement']} kappa={jv['cohen_kappa']} (n={jv['n_items']})")
    print(f"LLM  calls={m['cost_latency']['llm']['calls']} est_cost=${m['cost_latency']['llm']['estimated_paid_cost_usd']}")
