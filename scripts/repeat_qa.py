"""Ask the labeled questions again WITHOUT the response cache, to see how much the QA scores move between runs.

    python scripts/repeat_qa.py experiments/repeat_1

Uses the index of the last `run.py eval` (outputs/eval/index). Needs an API key.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CACHE_DIR"] = tempfile.mkdtemp(prefix="qa_repeat_")      # empty cache: every call is a real one

from src import config, llm  # noqa: E402
from src.evaluation.qa_metrics import evaluate_qa  # noqa: E402
from src.index import Index  # noqa: E402
from src.qa import run_ask  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / "outputs" / "eval"
    gold = [json.loads(l) for l in (ROOT / "labels" / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = out / "questions.tmp.jsonl"
    questions.write_text("".join(json.dumps({"id": q["id"], "question": q["question"]}) + "\n" for q in gold), encoding="utf-8")
    answers = {a["id"]: a for a in run_ask(questions, out / "answers.jsonl", work / "index", keep_debug=True)}
    questions.unlink()
    resumes = [json.loads(f.read_text(encoding="utf-8")) for f in (work / "extracted").glob("*.json")]
    page_text = {(r["resume_id"], p["page"]): p["text"] for r in resumes for p in r["meta"]["pages"]}
    metrics, rows = evaluate_qa(gold, answers, page_text, {c.chunk_id: c.text for c in Index(work / "index").chunks})
    result = {"config": config.variant(), "qa": metrics, "llm": llm.STATS.as_dict(),
              "failed_calls": [i for i, a in answers.items() if a["_debug"].get("error")]
              + [r["id"] for r in rows if str(r.get("judge_reason", "")).startswith("judge error")]}
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "details.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
