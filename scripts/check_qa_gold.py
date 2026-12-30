"""Sanity-check labels/qa_gold.jsonl against the extracted page text.

For every question: required fields exist, ids are unique, sources point to an existing
(resume_id, page), and every `evidence` string appears (case/whitespace-insensitive) on one of
the source pages. Unanswerable questions must have answerable=false and no sources.

    python scripts/check_qa_gold.py [--labels labels/qa_gold.jsonl] [--extracted outputs/extracted]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


def ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="labels/qa_gold.jsonl")
    ap.add_argument("--extracted", default="outputs/extracted")
    a = ap.parse_args()

    pages = {}
    for f in Path(a.extracted).glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for p in d["meta"]["pages"]:
            pages[(d["resume_id"], p["page"])] = ws(p["text"])

    qs = [json.loads(line) for line in Path(a.labels).read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = []
    dup = [k for k, n in Counter(q["id"] for q in qs).items() if n > 1]
    if dup:
        problems.append(f"duplicate ids: {dup}")
    for q in qs:
        qid = q.get("id")
        for k in ("id", "type", "question", "answer", "answerable", "sources"):
            if k not in q:
                problems.append(f"{qid}: missing field {k}")
        if not q.get("answerable", True):
            if q.get("sources"):
                problems.append(f"{qid}: unanswerable question should have no sources")
            continue
        src = [(s["resume_id"], int(s["page"])) for s in q.get("sources", [])]
        if not src:
            problems.append(f"{qid}: answerable question without sources")
        for s in src:
            if s not in pages:
                problems.append(f"{qid}: source {s} not found in extracted pages")
        for ev in q.get("evidence", []):
            if not any(ws(ev) in pages.get(s, "") for s in src):
                problems.append(f"{qid}: evidence not on any source page: {ev!r}")

    by_type = Counter(q.get("type") for q in qs)
    n_un = sum(1 for q in qs if not q.get("answerable", True))
    print(f"{len(qs)} questions | by type: {dict(by_type)} | unanswerable: {n_un}")
    for p in problems:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
