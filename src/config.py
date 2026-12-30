"""Central configuration. All values can be overridden through environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Minimum seconds between two *uncached* API calls (free tier is rate limited).
GEMINI_MIN_INTERVAL = float(_env("GEMINI_MIN_INTERVAL", "4"))
GEMINI_MAX_RETRIES = int(_env("GEMINI_MAX_RETRIES", "6"))
# Price (USD per 1M tokens) used only to *estimate* paid-tier cost in reports.
PRICE_INPUT_PER_M = float(_env("PRICE_INPUT_PER_M", "0.30"))
PRICE_OUTPUT_PER_M = float(_env("PRICE_OUTPUT_PER_M", "2.50"))

EMBED_MODEL = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Pipeline variants (used by Task 2 experiments; defaults = final system, see REPORT.md)
SCAN_TEXT_SOURCE = _env("SCAN_TEXT_SOURCE", "vision")      # vision | ocr
CHUNKING = _env("CHUNKING", "section")                     # section | token
RETRIEVAL = _env("RETRIEVAL", "hybrid")                    # hybrid | dense | bm25
TOP_K = int(_env("TOP_K", "8"))
# excerpts per candidate when a question names 2-4 candidates; 100 = the whole resume (baseline was 3)
PER_CANDIDATE_K = int(_env("PER_CANDIDATE_K", "100"))
# what to do when a quote is not in the chunk the model named (baseline was nearest_line):
#   nearest_line = use the most similar line of that chunk | relocate = find it elsewhere in the same resume, else drop
CITATION_FIX = _env("CITATION_FIX", "relocate")

CACHE_DIR = Path(_env("CACHE_DIR", str(ROOT / "cache")))
MODEL_DIR = Path(_env("MODEL_DIR", str(ROOT / ".models")))      # local embedding model
INDEX_DIR = Path(_env("INDEX_DIR", str(ROOT / ".index")))
DATA_DIR = Path(_env("DATA_DIR", str(ROOT / "data" / "resumes")))
WORK_DIR = Path(_env("WORK_DIR", str(ROOT / "outputs")))
SCHEMA_PATH = ROOT / "resume.schema.json"
JD_PATH = ROOT / "job_description.md"

SEED = 42
RESUME_EXTS = {".pdf", ".png", ".jpg", ".jpeg"}


def variant() -> dict:
    return {
        "model": GEMINI_MODEL,
        "embed_model": EMBED_MODEL,
        "scan_text_source": SCAN_TEXT_SOURCE,
        "chunking": CHUNKING,
        "retrieval": RETRIEVAL,
        "top_k": TOP_K,
        "per_candidate_k": PER_CANDIDATE_K,
        "citation_fix": CITATION_FIX,
    }
