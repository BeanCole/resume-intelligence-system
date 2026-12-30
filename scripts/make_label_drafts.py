"""Create hand-labeling drafts from the system's extraction output.

  python scripts/make_label_drafts.py 780 14 Image_37 Image_83 9ed5a3667eb5d8da

For each resume_id, copies outputs/extracted/<id>.json to labels/drafts/<id>.json keeping only the
labeled fields, plus "_reviewed": false. A human then corrects the draft against the original image
(see labels/LABELING_GUIDE.md), sets "_reviewed": true, and runs scripts/build_ie_gold.py.
An existing draft is never overwritten (so hand corrections are not lost).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs" / "extracted"
DRAFTS = ROOT / "labels" / "drafts"
FIELDS = ["name", "email", "phone", "education", "experience", "skills", "projects", "certifications"]


def main(ids: list[str]):
    if not ids:
        raise SystemExit(__doc__)
    DRAFTS.mkdir(parents=True, exist_ok=True)
    for rid in ids:
        out = DRAFTS / f"{rid}.json"
        if out.exists():
            print(f"skip {out.name}: draft already exists (delete it first to regenerate)")
            continue
        src = SRC / f"{rid}.json"
        if not src.exists():
            print(f"skip {rid}: {src} not found - run extract first")
            continue
        d = json.loads(src.read_text(encoding="utf-8"))
        draft = {"_reviewed": False, "_source_file": d["meta"]["source_file"], **{k: d.get(k) for k in FIELDS}}
        out.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"draft -> {out.relative_to(ROOT)}  (open data/resumes/{d['meta']['source_file']} side by side)")


if __name__ == "__main__":
    main(sys.argv[1:])
