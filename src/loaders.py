"""Load a resume file into per-page text.

File type is detected from content, not from the file name:
  * text_pdf     - PDF whose pages have a text layer (PyMuPDF)
  * scanned_pdf  - PDF page without (enough) text -> rendered to PNG -> vision LLM or OCR
  * image        - JPG/PNG -> vision LLM or OCR
A PDF can mix text and scanned pages; the decision is made per page.
"""
from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz
from PIL import Image as PILImage, ImageOps

from . import config, llm

MIN_TEXT_CHARS = 40       # below this a PDF page is treated as scanned
RENDER_DPI = 200
MAX_IMAGE_SIDE = 2000

TRANSCRIBE_SYSTEM = (
    "You are a precise OCR engine for resumes. Transcribe ALL visible text of the page exactly as written "
    "(keep original language, spelling, emails, phone numbers, dates). Do not summarize, translate or add anything. "
    "Reading order: if the page has several columns or a sidebar, transcribe one column/block completely before "
    "the next (top-to-bottom, left-to-right). Put every section heading on its own line. Output plain text only."
)


@dataclass
class Page:
    num: int                  # 1-based
    text: str
    source: str               # pdf_text | vision | ocr


@dataclass
class Document:
    resume_id: str
    path: str
    file_type: str            # text_pdf | scanned_pdf | image
    pages: list[Page] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"=== PAGE {p.num} ===\n{p.text}" for p in self.pages)


def resume_id_for(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assign_ids(files: list[Path]) -> dict[Path, str]:
    """resume_id per file: the file stem, or stem_ext when several files share a stem (cv.pdf + cv.png), so that no
    resume silently replaces another."""
    stems = Counter(resume_id_for(f).lower() for f in files)
    ids, used = {}, {s for s, n in stems.items() if n == 1}
    for f in files:
        rid = resume_id_for(f)
        if stems[rid.lower()] > 1:
            base = rid = f"{rid}_{f.suffix.lstrip('.').lower()}"
            n = 2
            while rid.lower() in used:          # same name and extension in two sub-folders
                rid, n = f"{base}_{n}", n + 1
            used.add(rid.lower())
        ids[f] = rid
    return ids


def path_order(p: Path) -> list[str]:
    """Case-insensitive sort key: Windows and Linux order paths differently, and the resume order ends up in the
    prompt (and so in the cache key)."""
    return [part.lower() for part in p.parts]


def list_resumes(input_dir: Path) -> list[Path]:
    return sorted((p for p in Path(input_dir).rglob("*") if p.is_file() and p.suffix.lower() in config.RESUME_EXTS),
                  key=path_order)


def _normalize_image(img: PILImage.Image) -> bytes:
    img = ImageOps.exif_transpose(img).convert("RGB")
    scale = MAX_IMAGE_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def image_to_text(png: bytes, source: str | None = None) -> tuple[str, str]:
    source = source or config.SCAN_TEXT_SOURCE
    if source == "ocr":
        from .ocr import ocr_image
        return ocr_image(png), "ocr"
    try:
        text = llm.generate("transcribe", TRANSCRIBE_SYSTEM,
                            [llm.Image(png), "Transcribe this resume page."], json_mode=False).strip()
    except llm.EmptyResponseError:
        text = ""
    if len(text) >= MIN_TEXT_CHARS:
        return text, "vision"
    # vision LLM gave (almost) nothing even after retries -> local OCR so the page is never lost
    from .ocr import ocr_image
    print("  [loader] vision transcription empty -> falling back to local OCR")
    return ocr_image(png), "ocr"


def load_document(path: str | Path, scan_source: str | None = None, resume_id: str | None = None) -> Document:
    path = Path(path)
    rid = resume_id or resume_id_for(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pdf = fitz.open(path)
        pages, scanned = [], 0
        for i, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if len(text) >= MIN_TEXT_CHARS:
                pages.append(Page(i, text, "pdf_text"))
            else:
                scanned += 1
                pix = page.get_pixmap(dpi=RENDER_DPI)
                img = PILImage.open(io.BytesIO(pix.tobytes("png")))
                t, src = image_to_text(_normalize_image(img), scan_source)
                pages.append(Page(i, t, src))
        ftype = "scanned_pdf" if scanned else "text_pdf"
        return Document(rid, str(path), ftype, pages)
    img = PILImage.open(path)
    t, src = image_to_text(_normalize_image(img), scan_source)
    return Document(rid, str(path), "image", [Page(1, t, src)])
