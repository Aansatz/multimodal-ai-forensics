"""OCR engine based on RapidOCR (ONNX runtime, pure Python, no Tesseract binary needed).

Upgrades:
  1) Clean reading-order line clustering (adaptive row height tolerance, top-to-bottom, left-to-right).
  2) Stray non-Latin / CJK 1-2 character noise filter (e.g. `三` from hamburger menus / table borders)
     whenever >85% of alphabetic text is Latin/Turkish script.
  3) Multi-column / fragmented table detector returning localized `ocr_quality_warning`.
"""
from __future__ import annotations

import io
import logging
import re
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger("ocr")

_engine = None
_flavor = ""
_lock = threading.Lock()

_LATIN_TR_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")
_CJK_NOISE_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_WORD_RE = re.compile(r"\b[A-Za-zÇĞİÖŞÜçğıöşü]{2,}\b")

OCR_TABLE_WARNING = {
    "tr": "Çok sütunlu tablo veya parçalı arayüz metni algılandı. Güvenilir AI tespiti için düz paragraf içeren bir bölge seçin veya metni aşağıda düzenleyin.",
    "en": "Fragmented multi-column table or UI text detected. For reliable AI detection, capture a clean prose paragraph region or edit the text below.",
}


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
    return RapidOCR()


def get_engine():
    global _engine
    with _lock:
        if _engine is None:
            _engine = _create_engine()
        return _engine


def _box_geom(box) -> Tuple[float, float, float, float]:
    """Return `(top, left, right, height)`."""
    pts = np.asarray(box, dtype=float).reshape(-1, 2)
    left, right = float(pts[:, 0].min()), float(pts[:, 0].max())
    top, bottom = float(pts[:, 1].min()), float(pts[:, 1].max())
    return top, left, right, max(1.0, bottom - top)


def _filter_script_noise(items: List[Tuple[object, str]]) -> Tuple[List[Tuple[object, str]], int]:
    """Strip isolated 1-2 char CJK/symbol OCR hallucinations (like `三`) when >85% of letters are Latin/Turkish."""
    all_txt = " ".join(t for _, t in items)
    latin_cnt = len(_LATIN_TR_RE.findall(all_txt))
    cjk_cnt = len(_CJK_NOISE_RE.findall(all_txt))
    total_alpha = latin_cnt + cjk_cnt
    dominant_latin = total_alpha >= 10 and (latin_cnt / total_alpha) > 0.85

    cleaned: List[Tuple[object, str]] = []
    removed = 0
    for box, raw_t in items:
        txt = raw_t.strip()
        if not txt:
            continue
        if dominant_latin:
            # Drop entire box if it is purely 1-2 CJK characters (e.g. menu icon `三` or border `口`)
            no_space = re.sub(r"\s+", "", txt)
            if len(no_space) <= 2 and _CJK_NOISE_RE.fullmatch(no_space):
                removed += 1
                continue
            # Also strip isolated 1-2 CJK characters attached to edges of Latin tokens
            stripped = re.sub(
                r"(?:^|\s)[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{1,2}(?=\s|$)",
                " ",
                txt,
            ).strip()
            if stripped != txt:
                removed += 1
                txt = stripped
            if not txt:
                continue
        cleaned.append((box, txt))
    return cleaned, removed


def _assemble_and_diagnose(items: List[Tuple[object, str]]) -> Tuple[str, bool, int]:
    """Cluster OCR boxes into reading-order lines and detect fragmented multi-column tables."""
    if not items:
        return "", False, 0

    filtered, removed_noise = _filter_script_noise(items)
    if not filtered:
        return "", False, removed_noise

    geoms = [(*_box_geom(b), t) for b, t in filtered]
    med_h = float(np.median([g[3] for g in geoms])) if geoms else 18.0
    geoms.sort(key=lambda g: (g[0] + g[3] * 0.5, g[1]))

    rows: List[dict] = []
    for top, left, right, h, txt in geoms:
        cy = top + h * 0.5
        best_row = None
        best_dy = 1e9
        tol = max(med_h, h) * 0.55
        for row in rows:
            dy = abs(row["cy"] - cy)
            if dy <= tol and dy < best_dy:
                best_dy = dy
                best_row = row
        if best_row is not None:
            n_prev = len(best_row["cells"])
            best_row["cy"] = (best_row["cy"] * n_prev + cy) / (n_prev + 1)
            best_row["h"] = max(best_row["h"], h)
            best_row["cells"].append((left, right, txt))
        else:
            rows.append({"cy": cy, "h": h, "cells": [(left, right, txt)]})

    rows.sort(key=lambda r: r["cy"])
    lines_out: List[str] = []
    multi_col_rows = 0
    for r in rows:
        cells = sorted(r["cells"], key=lambda c: c[0])
        wide_gaps = 0
        parts = []
        for idx, (l_x, r_x, txt) in enumerate(cells):
            if idx > 0:
                gap = l_x - cells[idx - 1][1]
                if gap > max(r["h"] * 2.2, 28.0):
                    wide_gaps += 1
                    parts.append("  |  " + txt)
                else:
                    parts.append(" " + txt)
            else:
                parts.append(txt)
        if wide_gaps >= 1:
            multi_col_rows += 1
        lines_out.append("".join(parts).strip())

    assembled = "\n".join(ln for ln in lines_out if ln)

    # Detect fragmented multi-column table / UI list
    short_boxes = sum(1 for _, _, _, _, txt in geoms if len(_WORD_RE.findall(txt)) <= 3)
    full_sents = len(re.findall(r"[A-ZÇĞİÖŞÜ][^\n.!?]{25,400}[.!?]", assembled))
    is_table_like = bool(
        (len(rows) >= 3 and multi_col_rows / max(1, len(rows)) >= 0.40 and full_sents < 2)
        or (len(geoms) >= 6 and short_boxes / len(geoms) >= 0.75 and full_sents < 2)
    )
    return assembled, is_table_like, removed_noise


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

    if max(img.size) < 900:
        f = 900 / max(img.size)
        img = img.resize((int(img.width * f), int(img.height * f)), Image.Resampling.LANCZOS)
    arr = np.asarray(img)[:, :, ::-1].copy()

    t0 = time.time()
    items: List[Tuple[object, str]] = []
    scores: List[float] = []
    try:
        engine = get_engine()
        if _flavor == "rapidocr_onnxruntime":
            result, _ = engine(arr)
            for box, text, score in (result or []):
                if float(score) >= 0.35:
                    items.append((box, text))
                    scores.append(float(score))
        else:
            out = engine(arr)
            txts = getattr(out, "txts", None)
            boxes = getattr(out, "boxes", None)
            sc = getattr(out, "scores", None)
            if txts is not None and boxes is not None:
                raw_scores = [float(s) for s in (sc if sc is not None else [1.0] * len(txts))]
                for b, t, s in zip(boxes, txts, raw_scores):
                    if s >= 0.35:
                        items.append((b, t))
                        scores.append(s)
    except OCRUnavailable:
        raise
    except Exception as exc:
        log.exception("OCR failed")
        raise OCRUnavailable(f"{type(exc).__name__}: {exc}"[:300]) from exc

    text, is_table_like, removed_noise = _assemble_and_diagnose(items)
    return {
        "text": text,
        "lines": len(text.splitlines()) if text else 0,
        "avg_confidence": round(float(np.mean(scores)), 4) if scores else 0.0,
        "is_table_like": is_table_like,
        "removed_noise_tokens": removed_noise,
        "ocr_quality_warning": OCR_TABLE_WARNING if is_table_like else None,
        "engine": _flavor,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
