"""OCR engine based on RapidOCR (ONNX runtime, pure Python, no Tesseract binary needed).

Supports both packages:
  * ``rapidocr_onnxruntime`` (Python <= 3.12) -> engine(img) -> (result, elapse)
  * ``rapidocr``             (Python 3.13+)   -> engine(img) -> object with .txts/.boxes/.scores
"""
from __future__ import annotations

import io
import logging
import threading
import time
from typing import List, Optional

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger("ocr")

_engine = None
_flavor = ""
_lock = threading.Lock()


class OCRUnavailable(RuntimeError):
    pass


def _create_engine():
    global _flavor
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore
        _flavor = "rapidocr_onnxruntime"
        return RapidOCR()
    except ImportError:
        pass
    try:
        from rapidocr import RapidOCR  # type: ignore
    except ImportError as exc:
        raise OCRUnavailable("rapidocr is not installed") from exc
    _flavor = "rapidocr"
    # The default PP-OCRv6 multilingual model reads Turkish diacritics (ğ ş ı İ ö ü ç) well.
    return RapidOCR()


def get_engine():
    global _engine
    with _lock:
        if _engine is None:
            _engine = _create_engine()
        return _engine


def _box_top_left(box) -> tuple:
    pts = np.asarray(box, dtype=float).reshape(-1, 2)
    return float(pts[:, 1].min()), float(pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min())


def _assemble(items: List[tuple]) -> str:
    """items: (box, text). Group boxes into lines by vertical overlap, left-to-right inside a line."""
    if not items:
        return ""
    rows = []
    for box, text in sorted(items, key=lambda it: _box_top_left(it[0])[:2]):
        top, left, h = _box_top_left(box)
        cy = top + h / 2
        for row in rows:
            if abs(row["cy"] - cy) < max(row["h"], h) * 0.5:
                row["items"].append((left, text))
                row["cy"] = (row["cy"] + cy) / 2
                row["h"] = max(row["h"], h)
                break
        else:
            rows.append({"cy": cy, "h": h, "items": [(left, text)]})
    rows.sort(key=lambda r: r["cy"])
    return "\n".join(" ".join(t for _, t in sorted(r["items"])) for r in rows)


def run_ocr(data: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"invalid_image: {exc}") from exc

    # Upscale very small crops: detection quality drops sharply under ~40 px text height.
    if max(img.size) < 900:
        f = 900 / max(img.size)
        img = img.resize((int(img.width * f), int(img.height * f)), Image.Resampling.LANCZOS)
    arr = np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR for OpenCV based engines

    t0 = time.time()
    items: List[tuple] = []
    scores: List[float] = []
    try:
        engine = get_engine()
        if _flavor == "rapidocr_onnxruntime":
            result, _ = engine(arr)
            for box, text, score in (result or []):
                items.append((box, text))
                scores.append(float(score))
        else:
            out = engine(arr)
            txts = getattr(out, "txts", None)
            boxes = getattr(out, "boxes", None)
            sc = getattr(out, "scores", None)
            if txts is not None and boxes is not None:
                for b, t in zip(boxes, txts):
                    items.append((b, t))
                scores = [float(s) for s in (sc if sc is not None else [])]
    except OCRUnavailable:
        raise
    except Exception as exc:
        log.exception("OCR failed")
        raise OCRUnavailable(f"{type(exc).__name__}: {exc}"[:300]) from exc
    text = _assemble(items)
    return {
        "text": text,
        "lines": len(text.splitlines()) if text else 0,
        "avg_confidence": round(float(np.mean(scores)), 4) if scores else 0.0,
        "engine": _flavor,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
