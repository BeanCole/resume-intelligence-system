"""Build / refresh labels/ie_gold.json.

Ground truth comes from two places:
  1. synthetic personas (data/synthetic/personas/*.json) -> exact, since we generated the PDFs from them
  2. hand-corrected drafts  (labels/drafts/*.json)        -> scanned PDFs / images labeled by hand
Entries from both are normalized with the same normalize_resume() the system uses, so dates and
empty values have one format. Running the script again only overwrites entries from these sources.

  python scripts/build_ie_gold.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.normalize import normalize_resume  # noqa: E402

PERSONAS = ROOT / "data" / "synthetic" / "personas"
DRAFTS = ROOT / "labels" / "drafts"
OUT = ROOT / "labels" / "ie_gold.json"
FIELDS = ["name", "email", "phone", "education", "experience", "skills", "projects", "certifications"]


def to_label(d: dict) -> dict:
    n = normalize_resume(d)
    return {k: n[k] for k in FIELDS}


def main():
    gold = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    added = {"persona": 0, "hand": 0}
    for f in sorted(PERSONAS.glob("*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        gold[p["resume_id"]] = {**to_label(p), "_source": "synthetic persona"}
        added["persona"] += 1
    for f in sorted(DRAFTS.glob("*.json")) if DRAFTS.exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d.get("_reviewed"):
            print(f"skip {f.name}: not marked \"_reviewed\": true yet")
            continue
        gold[f.stem] = {**to_label(d), "_source": "hand-corrected draft"}
        added["hand"] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(sorted(gold.items())), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{OUT}: {len(gold)} resumes ({added['persona']} from personas, {added['hand']} hand-labeled)")


if __name__ == "__main__":
    main()
