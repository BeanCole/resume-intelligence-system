"""Render synthetic personas into text PDFs (dataset preparation only).

  python scripts/make_text_pdfs.py                 # all personas
  python scripts/make_text_pdfs.py --only t01_minh_tran

persona JSON (data/synthetic/personas/*.json)  --jinja2-->  HTML (data/synthetic/templates/<template>.html)
--Microsoft Edge headless "print to PDF"-->  data/resumes/<resume_id>.pdf  (real text layer)
The persona JSON is also the ground truth for that resume (see scripts/build_ie_gold.py).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parent.parent
PERSONAS = ROOT / "data" / "synthetic" / "personas"
TEMPLATES = ROOT / "data" / "synthetic" / "templates"
OUT = ROOT / "data" / "resumes"
EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def human_date(s) -> str:
    """'2023-08' -> 'Aug 2023', '2023' -> '2023', 'Present' -> 'Present'."""
    if not s:
        return ""
    s = str(s)
    if len(s) == 7 and s[4] == "-":
        return f"{MONTHS[int(s[5:]) - 1]} {s[:4]}"
    return s


def numeric_date(s) -> str:
    """'2023-08' -> '08/2023' (alternative date style used by some templates)."""
    if not s:
        return ""
    s = str(s)
    if len(s) == 7 and s[4] == "-":
        return f"{s[5:]}/{s[:4]}"
    return s


def find_browser() -> str:
    for c in EDGE_CANDIDATES:
        if Path(c).exists():
            return c
    found = shutil.which("msedge") or shutil.which("chrome") or shutil.which("chromium")
    if not found:
        raise SystemExit("Microsoft Edge / Chrome not found")
    return found


def render(persona: dict, browser: str) -> Path:
    env = Environment(loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined, autoescape=True)
    env.filters["d"] = human_date
    env.filters["dm"] = numeric_date
    html = env.get_template(f"{persona['template']}.html").render(p=persona)
    out = OUT / f"{persona['resume_id']}.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "resume.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp}/profile", f"--print-to-pdf={out}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="render a single resume_id")
    a = ap.parse_args()
    browser = find_browser()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sorted(PERSONAS.glob("*.json")):
        persona = json.loads(f.read_text(encoding="utf-8"))
        if a.only and persona["resume_id"] != a.only:
            continue
        print(f"{f.name} -> {render(persona, browser)}")


if __name__ == "__main__":
    main()
