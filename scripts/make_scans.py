"""Create scanned-PDF and photo/image variants of text PDFs (dataset preparation only).

  python scripts/make_scans.py --input data/source_pdf/x.pdf --kind scan  --output data/resumes/x_scan.pdf
  python scripts/make_scans.py --input data/source_pdf/y.pdf --kind photo --output data/resumes/y.jpg

scan  : grayscale, slight rotation (+-1.5 deg), blur, speckle noise, JPEG compression,
        re-wrapped as an image-only PDF (no text layer) - simulates a flatbed scan.
photo : perspective skew, uneven lighting, warm tint, stronger JPEG -> single JPG/PNG of page 1 -
        simulates a phone photo. Multi-page PDFs -> one image per page when --all-pages is set.
Randomness is seeded per file name so the dataset is reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import random
from pathlib import Path

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageEnhance, ImageFilter


def _rng(name: str) -> random.Random:
    return random.Random(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))


def render_pages(pdf_path: Path, dpi: int) -> list[Image.Image]:
    doc = fitz.open(pdf_path)
    return [Image.open(io.BytesIO(p.get_pixmap(dpi=dpi).tobytes("png"))).convert("RGB") for p in doc]


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def scan_effect(img: Image.Image, r: random.Random) -> Image.Image:
    img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(r.uniform(1.05, 1.3))
    img = img.rotate(r.uniform(-1.5, 1.5), resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.4, 0.9)))
    a = np.asarray(img, dtype=np.int16)
    nrng = np.random.default_rng(r.randint(0, 2**31))
    a = a + nrng.normal(0, r.uniform(4, 9), a.shape)
    speck = nrng.random(a.shape) < 0.0015
    a[speck] = 0
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB")
    return _jpeg(img, r.randint(55, 75))


def photo_effect(img: Image.Image, r: random.Random) -> Image.Image:
    w, h = img.size
    m = 0.04
    # perspective: map the page onto a slightly skewed quad
    dx = [r.uniform(0, m) * w for _ in range(4)]
    dy = [r.uniform(0, m) * h for _ in range(4)]
    quad = (dx[0], dy[0], dx[1], h - dy[1], w - dx[2], h - dy[2], w - dx[3], dy[3])
    canvas = Image.new("RGB", (w, h), (70, 60, 50))
    page = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC, fillcolor=(70, 60, 50))
    canvas.paste(page)
    a = np.asarray(canvas, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = r.uniform(0.2, 0.8) * w, r.uniform(0.2, 0.8) * h
    light = 1.0 - 0.25 * (((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) ** 0.5
    a = a * light[..., None] * np.array([1.0, 0.97, 0.90])
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.5, 1.1)))
    img = img.rotate(r.uniform(-3, 3), resample=Image.BICUBIC, expand=True, fillcolor=(70, 60, 50))
    return _jpeg(img, r.randint(60, 80))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--kind", choices=["scan", "photo", "image"], required=True,
                    help="image = clean PNG render (no degradation)")
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()
    r = _rng(a.output.name)
    pages = render_pages(a.input, a.dpi)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.kind == "scan":
        imgs = [scan_effect(p, r) for p in pages]
        out = fitz.open()
        for im in imgs:
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80)
            page = out.new_page(width=im.width * 72 / a.dpi, height=im.height * 72 / a.dpi)
            page.insert_image(page.rect, stream=buf.getvalue())
        out.save(a.output)
    else:
        if len(pages) > 1:
            print(f"warning: {a.input.name} has {len(pages)} pages; image output keeps page 1 only")
        im = photo_effect(pages[0], r) if a.kind == "photo" else pages[0]
        im.save(a.output, quality=85) if a.output.suffix.lower() in (".jpg", ".jpeg") else im.save(a.output)
    print(f"{a.input.name} -> {a.output} ({a.kind}, {len(pages)} page(s))")


if __name__ == "__main__":
    main()
