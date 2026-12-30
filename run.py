"""Resume Intelligence System - command line interface.

  python run.py extract --input <dir> --output <dir>
  python run.py index   --input <dir>
  python run.py ask     --questions <file.jsonl> --output <answers.jsonl>
  python run.py eval    --labels labels/ --output metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Windows consoles default to cp1252; resumes contain non-ASCII text.
for s in (sys.stdout, sys.stderr):
    try:
        s.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description="Resume Intelligence System")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="extract one JSON per resume (valid against resume.schema.json)")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)

    p = sub.add_parser("index", help="index extracted JSON and/or raw resumes")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--index-dir", type=Path, default=None, help="default: .index/")

    p = sub.add_parser("ask", help="answer questions, one JSON line per question")
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--index-dir", type=Path, default=None)

    p = sub.add_parser("eval", help="reproduce every metric from labels")
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data", type=Path, default=None, help="resume folder (default: data/resumes)")

    a = ap.parse_args(argv)
    t0 = time.time()
    from src import llm

    if a.cmd == "extract":
        from src.extract import run_extract
        run_extract(a.input, a.output)
    elif a.cmd == "index":
        from src.index import build_index
        build_index(a.input, a.index_dir)
    elif a.cmd == "ask":
        from src.qa import run_ask
        run_ask(a.questions, a.output, a.index_dir)
    elif a.cmd == "eval":
        from src.evaluation.runner import run_eval
        run_eval(a.labels, a.output, a.data)
    s = llm.STATS.as_dict()
    print(f"done in {time.time() - t0:.1f}s | llm calls={s['calls']} (cache hits {s['cache_hits']}) "
          f"tokens in/out={s['input_tokens']}/{s['output_tokens']} est. paid cost=${s['estimated_paid_cost_usd']}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
