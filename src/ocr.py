"""Local OCR alternative (RapidOCR, ONNX, CPU) used in the Task 2 'vision LLM vs OCR' experiment."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image as PILImage

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def ocr_image(png: bytes) -> str:
    img = np.array(PILImage.open(io.BytesIO(png)).convert("RGB"))
    result, _ = _get_engine()(img)
    if not result:
        return ""
    # result: [[box(4 points), text, score], ...]; group into lines by y-center, then sort by x.
    items = []
    for box, text, _score in result:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((sum(ys) / 4, min(xs), max(ys) - min(ys), text))
    items.sort()
    lines, cur, cur_y = [], [], None
    for y, x, h, text in items:
        if cur_y is not None and abs(y - cur_y) > max(h, 8) * 0.6:
            lines.append(" ".join(t for _, t in sorted(cur)))
            cur, cur_y = [], None
        cur.append((x, text))
        cur_y = y if cur_y is None else cur_y + (y - cur_y) / len(cur)   # running mean of the line
    if cur:
        lines.append(" ".join(t for _, t in sorted(cur)))
    return "\n".join(lines)
