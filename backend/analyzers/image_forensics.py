"""Upgraded Image Forensics (`/analyze/image`).

Combines:
  - Primary signal (85% weight): Pretrained Swin/ViT AI-image classifiers
      Fast Mode: `Organika/sdxl-detector`
      Max Accuracy Mode: Ensemble of `Organika/sdxl-detector` + `umm-maybe/AI-image-detector`
        (loaded sequentially via ModelManager so WhatsApp/JPEG-compressed AI images are caught
         without holding multiple models in RAM).
  - Supporting forensics (15% weight):
      EXIF / PNG / XMP / C2PA metadata provenance & AI tool signatures +
      2D FFT log-magnitude spectrum visualizer (`spectrum_png_base64`), high-frequency energy ratio,
      isolated spectral spike detection, JPEG ELA, and manipulation-safe grayscale archival guardrail.
"""
from __future__ import annotations

import base64
import io
import logging
import re
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps

from core import calibration, config, vlm_analyzer
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import CancelledError, check_deadline, manager

log = logging.getLogger("analyzers.image")

Image.MAX_IMAGE_PIXELS = 200_000_000

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

STRONG_SIGNATURES = [
    "stable diffusion", "midjourney", "dall-e", "dall·e", "dalle", "comfyui", "c2pa",
    "trainedalgorithmicmedia", "firefly", "novelai", "invokeai", "flux", "automatic1111",
]
WEAK_SIGNATURES = ["parameters", "prompt", "workflow"]
ALL_SIGNATURES = STRONG_SIGNATURES + WEAK_SIGNATURES

_EXIF_TAGS = ExifTags.TAGS

_LUT_STOPS = np.array([
    [0.00, 0, 0, 4],
    [0.14, 31, 12, 72],
    [0.29, 85, 15, 109],
    [0.43, 136, 34, 106],
    [0.57, 186, 54, 85],
    [0.71, 227, 89, 51],
    [0.86, 249, 140, 10],
    [1.00, 252, 255, 164],
], dtype=np.float64)


SCREENSHOT_UI_WARNING = L(
    "Dijital Ekran Görüntüsü / Arayüz (UI) Tespit Edildi — Görsel AI dedektörü fotoğraflar ve illüstrasyonlar için eğitilmiştir; uygulama/web ekran görüntülerinde yanlış pozitif verebilir. Ekrandaki metni analiz etmek için 'Görseldeki Metni Oku (OCR)' butonunu kullanın.",
    "Digital Screenshot / UI Detected — The image AI detector is trained for photos and illustrations and may trigger false positives on software/web screenshots. Use 'Extract Text (OCR)' to analyze text on screen.",
)

ARCHIVAL_GRAYSCALE_WARNING = L(
    "Siyah-beyaz / analog arşiv görüntüsü tespit edildi; yerel piksel modeli bu formatta yanılabilir. Olası montaj veya manipülasyon doğrulaması için VLM (Anlamsal Derin Analiz) açılması önerilir.",
    "Grayscale / archival analog footage detected; local pixel classifiers can misfire on this format. Enable VLM (Semantic Deep Analysis) to verify potential manipulation or compositing.",
)

SCREENSHOT_UI_VERDICT = {
    "key": "ui_screenshot",
    "label": L(
        "Dijital Ekran Görüntüsü / Arayüz (Belirsiz)",
        "Digital Screenshot / UI (Uncertain)",
    ),
}

LOW_RES_VERDICT = {
    "key": "low_resolution",
    "label": L(
        "Düşük Çözünürlük – Piksel Analizi Belirsiz",
        "Low Resolution – Pixel Analysis Uncertain",
    ),
}


def build_low_res_warning(w: int, h: int) -> dict:
    return L(
        f"Düşük Çözünürlük Tespit Edildi ({w}×{h}) — Piksel tabanlı AI tespiti 300px altındaki sıkıştırılmış görsellerde güvenilir değildir. Orijinal görseli yükleyin veya 'Anlamsal Derin Analiz (VLM)' katmanını açın.",
        f"Low Resolution Detected ({w}×{h}) — Pixel-based AI detection is unreliable on compressed images under 300px. Upload the original image or enable 'Semantic Deep Analysis (VLM)'.",
    )


def _detect_grayscale_archival(rgb_img: Image.Image) -> Tuple[bool, dict]:
    """Detect grayscale / monochrome / very low-saturation archival, radar, or CRT footage."""
    arr = np.asarray(rgb_img, dtype=np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[:, :, 1].mean())
    spread = np.max(arr, axis=-1).astype(np.int16) - np.min(arr, axis=-1).astype(np.int16)
    p90_spread = float(np.percentile(spread, 90.0))
    is_gray = bool(mean_sat <= 22.0 and p90_spread <= 24.0)
    return is_gray, {
        "is_grayscale": is_gray,
        "mean_saturation": round(mean_sat, 2),
        "p90_channel_spread": round(p90_spread, 2),
    }


def crop_letterbox_bars(rgb_img: Image.Image) -> Tuple[Image.Image, dict]:
    """Detect and auto-crop uniform black/dark letterbox or pillarbox bars (>10% of frame)
    common in mobile/web video-player screenshots, while leaving pure dark-mode UI tables untouched.
    """
    arr = np.asarray(rgb_img, dtype=np.uint8)
    h, w = arr.shape[:2]
    info_none = {
        "cropped": False,
        "original_size": [w, h],
        "cropped_size": [w, h],
        "box": [0, 0, w, h],
        "removed_ratio": 0.0,
    }
    if min(w, h) < 96:
        return rgb_img, info_none

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def _is_dark_bar_line(vals: np.ndarray) -> bool:
        if float(vals.mean()) > 24.0:
            return False
        p05, p95 = np.percentile(vals, [5.0, 95.0])
        if float(p95 - p05) > 18.0:
            return False
        if float((vals > 95.0).mean()) > 0.015:
            return False
        return True

    top = 0
    while top < int(h * 0.38) and _is_dark_bar_line(gray[top, :]):
        top += 1
    bottom = h
    while (h - bottom) < int(h * 0.38) and bottom > top + 48 and _is_dark_bar_line(gray[bottom - 1, :]):
        bottom -= 1

    sub_gray = gray[top:bottom, :]
    left = 0
    while left < int(w * 0.38) and _is_dark_bar_line(sub_gray[:, left]):
        left += 1
    right = w
    while (w - right) < int(w * 0.38) and right > left + 48 and _is_dark_bar_line(sub_gray[:, right - 1]):
        right -= 1

    v_bar_ratio = (top + (h - bottom)) / float(max(1, h))
    h_bar_ratio = (left + (w - right)) / float(max(1, w))
    if v_bar_ratio < 0.10:
        top, bottom = 0, h
        v_bar_ratio = 0.0
    if h_bar_ratio < 0.10:
        left, right = 0, w
        h_bar_ratio = 0.0

    if v_bar_ratio == 0.0 and h_bar_ratio == 0.0:
        return rgb_img, info_none

    cw, ch = right - left, bottom - top
    if cw < max(48, int(w * 0.35)) or ch < max(48, int(h * 0.35)):
        return rgb_img, info_none

    interior = gray[top:bottom, left:right]
    int_mean = float(interior.mean())
    int_std = float(interior.std())
    if int_mean < 34.0 and int_std < 26.0:
        return rgb_img, info_none

    cropped_im = rgb_img.crop((left, top, right, bottom))
    removed_ratio = round(1.0 - (cw * ch) / float(max(1, w * h)), 4)
    return cropped_im, {
        "cropped": True,
        "original_size": [w, h],
        "cropped_size": [cw, ch],
        "box": [int(left), int(top), int(right), int(bottom)],
        "removed_ratio": removed_ratio,
    }


def _ela_analysis(rgb_img: Image.Image, quality: int = 90) -> dict:
    """Pure Pillow/NumPy JPEG Error Level Analysis (ELA) for composited meme splicing & heavy recompression."""
    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recomp = Image.open(buf).convert("RGB")

    a = np.asarray(rgb_img, dtype=np.float32)
    b = np.asarray(recomp, dtype=np.float32)
    diff = np.abs(a - b).mean(axis=-1)

    ela_mean = float(diff.mean())
    ela_p95 = float(np.percentile(diff, 95.0))

    h, w = diff.shape
    bh, bw = max(1, h // 16), max(1, w // 16)
    if bh >= 3 and bw >= 3:
        trimmed = diff[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3))
        med = float(np.median(trimmed))
        mad = float(np.median(np.abs(trimmed - med))) + 1e-3
        max_blk = float(trimmed.max())
        p90_blk = float(np.percentile(trimmed, 90.0))
        regional_contrast = max_blk / max(0.75, med)
        outliers = (trimmed > (med + 3.5 * mad)) & (trimmed > 8.5)
        outlier_ratio = float(outliers.mean())
    else:
        regional_contrast = 1.0
        outlier_ratio = 0.0
        p90_blk = ela_mean

    splicing_suspect = bool(regional_contrast >= 4.2 and outlier_ratio >= 0.03 and ela_p95 >= 11.0)
    heavy_recompression = bool(ela_mean >= 7.5 or p90_blk >= 12.5)

    return {
        "ela_mean": round(ela_mean, 3),
        "ela_p95": round(ela_p95, 3),
        "regional_contrast": round(regional_contrast, 3),
        "outlier_block_ratio": round(outlier_ratio, 4),
        "splicing_suspect": splicing_suspect,
        "heavy_recompression": heavy_recompression,
    }


def detect_screenshot_or_ui(
    rgb_img: Image.Image,
    img_format: Optional[str],
    meta: dict,
    signatures: List[dict],
) -> Tuple[bool, dict]:
    """Pure OpenCV/NumPy detector distinguishing pure software/table/chat UI screenshots
    from video-frame or photographic screenshots (which contain rich central scene texture).
    """
    if meta.get("camera_detected") or signatures:
        return False, {
            "is_screenshot_or_ui": False,
            "contains_photographic_scene": True,
            "flat_pixel_ratio": 0.0,
            "center_flat_pixel_ratio": 0.0,
            "top8_palette_share": 0.0,
            "center_top8_palette_share": 0.0,
            "axis_aligned_edge_ratio": 0.0,
            "sharp_edge_ratio": 0.0,
            "grid_line_count": 0,
        }

    arr = np.asarray(rgb_img, dtype=np.uint8)
    h, w = arr.shape[:2]
    max_side = max(h, w)
    if max_side > 720:
        scale = 720.0 / float(max_side)
        arr = cv2.resize(
            arr,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_NEAREST,
        )
    sh, sw = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    kernel = np.ones((3, 3), dtype=np.uint8)
    local_range = cv2.dilate(gray, kernel) - cv2.erode(gray, kernel)
    flat_mask = local_range <= 2
    flat_ratio = float(flat_mask.mean())

    cy0, cy1 = int(sh * 0.175), max(int(sh * 0.175) + 16, int(sh * 0.825))
    cx0, cx1 = int(sw * 0.175), max(int(sw * 0.175) + 16, int(sw * 0.825))
    center_flat_ratio = float(flat_mask[cy0:cy1, cx0:cx1].mean())

    q = (arr[:, :, 0].astype(np.int32) >> 3) * 1024 + (arr[:, :, 1].astype(np.int32) >> 3) * 32 + (arr[:, :, 2].astype(np.int32) >> 3)
    counts = np.bincount(q.ravel(), minlength=32768)
    top8_share = float(np.sort(counts)[-8:].sum()) / float(max(1, sh * sw))

    cq = q[cy0:cy1, cx0:cx1]
    ccounts = np.bincount(cq.ravel(), minlength=32768)
    center_top8_share = float(np.sort(ccounts)[-8:].sum()) / float(max(1, cq.size))
    contains_photo_scene = bool(center_flat_ratio < 0.36 or center_top8_share < 0.50)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mag = np.hypot(gx, gy)
    strong_edges = mag > 40.0
    sharp_edge_ratio = float(strong_edges.mean())
    if int(strong_edges.sum()) >= 40:
        axis_edges = strong_edges & ((gx >= 2.8 * gy) | (gy >= 2.8 * gx))
        axis_ratio = float(axis_edges.sum()) / float(strong_edges.sum())
    else:
        axis_ratio = 0.0

    h_line_rows = int(((gy > 24.0) & (gx < 8.0)).mean(axis=1).__ge__(0.24).sum())
    v_line_cols = int(((gx > 24.0) & (gy < 8.0)).mean(axis=0).__ge__(0.24).sum())
    grid_lines = h_line_rows + v_line_cols

    dilated_flat = cv2.dilate(flat_mask.astype(np.uint8), kernel) > 0
    crisp_ui_edges = float((strong_edges & dilated_flat).mean())

    fmt_upper = (img_format or "").upper()
    aspect = float(w) / float(max(1, h))
    screen_like_meta = (not meta.get("camera_detected")) and (
        fmt_upper in ("PNG", "WEBP", "BMP") or (0.42 <= aspect <= 2.65 and not meta.get("has_exif"))
    )

    ui_points = 0
    if flat_ratio >= 0.56:
        ui_points += 2
    elif flat_ratio >= 0.44:
        ui_points += 1

    if top8_share >= 0.70:
        ui_points += 2
    elif top8_share >= 0.56:
        ui_points += 1

    if axis_ratio >= 0.54 and sharp_edge_ratio >= 0.010:
        ui_points += 2
    elif axis_ratio >= 0.45 and sharp_edge_ratio >= 0.008:
        ui_points += 1

    if grid_lines >= 3:
        ui_points += 2
    elif grid_lines >= 1:
        ui_points += 1

    if crisp_ui_edges >= 0.012:
        ui_points += 1
    if screen_like_meta:
        ui_points += 1

    is_ui = bool(
        (not contains_photo_scene)
        and flat_ratio >= 0.44
        and center_flat_ratio >= 0.40
        and top8_share >= 0.56
        and center_top8_share >= 0.52
        and sharp_edge_ratio >= 0.008
        and crisp_ui_edges >= 0.006
        and ui_points >= 6
    )

    return is_ui, {
        "is_screenshot_or_ui": is_ui,
        "contains_photographic_scene": contains_photo_scene,
        "ui_score_points": ui_points,
        "flat_pixel_ratio": round(flat_ratio, 4),
        "center_flat_pixel_ratio": round(center_flat_ratio, 4),
        "top8_palette_share": round(top8_share, 4),
        "center_top8_palette_share": round(center_top8_share, 4),
        "axis_aligned_edge_ratio": round(axis_ratio, 4),
        "sharp_edge_ratio": round(sharp_edge_ratio, 4),
        "crisp_ui_edge_ratio": round(crisp_ui_edges, 4),
        "grid_line_count": grid_lines,
    }


def _to_text(v) -> str:
    if isinstance(v, bytes):
        v = v[8:] if v[:8] in (b"ASCII\0\0\0", b"UNICODE\0", b"JIS\0\0\0\0\0") else v
        try:
            if v.startswith((b"\xff\xfe", b"\xfe\xff")):
                return v.decode("utf-16", errors="ignore")
            return v.decode("utf-8", errors="ignore")
        except Exception:
            return v.decode("latin-1", errors="ignore")
    return str(v)


def _collect_metadata(img: Image.Image, raw: bytes) -> Tuple[dict, List[Tuple[str, str]]]:
    texts: List[Tuple[str, str]] = []
    exif_out: Dict[str, str] = {}

    for k, v in (img.info or {}).items():
        if k in ("exif", "icc_profile"):
            continue
        sv = _to_text(v) if not isinstance(v, (tuple, list, dict)) else str(v)
        texts.append((str(k), sv))

    try:
        exif = img.getexif()
    except Exception:
        exif = None
    if exif:
        merged = dict(exif)
        try:
            merged.update(exif.get_ifd(0x8769))
        except Exception:
            pass
        if 0x8825 in merged:
            exif_out["GPS"] = "present"
        for tag, val in merged.items():
            if tag in (0x8769, 0x8825, 0x927C):
                continue
            name = _EXIF_TAGS.get(tag, str(tag))
            if isinstance(val, (bytes, str)):
                sv = _to_text(val)
                texts.append((name, sv))
            else:
                sv = str(val)
            exif_out[name] = sv[:200]

    camera_keys = (
        "Make", "Model", "LensModel", "DateTimeOriginal", "ExposureTime",
        "FNumber", "ISOSpeedRatings", "PhotographicSensitivity", "FocalLength",
    )
    camera = {k: exif_out[k] for k in camera_keys if k in exif_out}
    camera_detected = bool(
        ("Make" in exif_out or "Model" in exif_out)
        and any(k in exif_out for k in camera_keys[3:])
    )
    summary = {
        "has_exif": bool(exif_out),
        "camera_detected": camera_detected,
        "camera": camera,
        "software": exif_out.get("Software", ""),
        "has_gps": "GPS" in exif_out,
        "format_fields": {
            str(k): _to_text(v)[:160]
            for k, v in (img.info or {}).items()
            if k not in ("exif", "icc_profile", "xmp") and not isinstance(v, (tuple, list, dict))
        },
    }
    low = raw.lower()
    for marker in (b"c2pa", b"trainedalgorithmicmedia", b"contentcredentials"):
        if marker in low:
            texts.append(("raw:" + marker.decode(), marker.decode()))
    return summary, texts


def _find_signatures(texts: List[Tuple[str, str]]) -> List[dict]:
    found, seen = [], set()
    for source, value in texts:
        hay_key, hay_val = source.lower(), value.lower()
        for sig in ALL_SIGNATURES:
            in_key = sig in hay_key
            in_val = sig in hay_val
            if not (in_key or in_val):
                continue
            if sig in WEAK_SIGNATURES and not (in_key and len(value.strip()) > 20):
                continue
            if (sig, source) in seen:
                continue
            seen.add((sig, source))
            m = re.search(re.escape(sig), hay_val)
            pos = m.start() if m else 0
            snippet = value[max(0, pos - 30) : pos + 90].replace("\n", " ")
            found.append({
                "keyword": sig,
                "source": source,
                "strong": sig in STRONG_SIGNATURES,
                "snippet": snippet.strip()[:140],
            })
    return found


def _colorize(norm: np.ndarray) -> np.ndarray:
    xs = _LUT_STOPS[:, 0]
    rgb = np.stack([np.interp(norm, xs, _LUT_STOPS[:, c]) for c in (1, 2, 3)], axis=-1)
    return rgb.astype(np.uint8)


def _fft_analysis(img: Image.Image) -> Tuple[dict, str]:
    gray = ImageOps.exif_transpose(img).convert("L")
    w, h = gray.size
    s = min(w, h, 512)
    if s < 16:
        raise ValueError("image too small")
    left, top = (w - s) // 2, (h - s) // 2
    arr = np.asarray(gray.crop((left, top, left + s, top + s)), dtype=np.float64)
    arr = arr - arr.mean()
    win = np.outer(np.hanning(s), np.hanning(s))
    spec = np.fft.fftshift(np.fft.fft2(arr * win))
    mag = np.abs(spec)
    logmag = np.log1p(mag)

    yy, xx = np.indices((s, s))
    c = s / 2.0
    r = np.hypot(yy - c, xx - c) / max(1.0, (s / 2.0))
    power = mag ** 2
    mask_all = (r > 0.02) & (r <= 1.0)
    mask_hf = (r > 0.5) & (r <= 1.0)
    total = float(power[mask_all].sum()) or 1e-12
    hf_ratio = float(power[mask_hf].sum() / total)

    bins = np.minimum((r * 64).astype(int), 63)
    radial_med = np.zeros(64)
    for b in range(32, 64):
        sel = (bins == b) & mask_hf
        radial_med[b] = np.median(logmag[sel]) if sel.any() else 0.0
    resid = logmag - radial_med[bins]
    hf_res = resid[mask_hf]
    std = float(hf_res.std()) or 1e-9
    z = (hf_res - hf_res.mean()) / std if hf_res.size else np.zeros(1)
    spike_count = int((z > 6.0).sum())

    lo, hi = np.percentile(logmag, [1.0, 99.7])
    norm = np.clip((logmag - lo) / max(hi - lo, 1e-9), 0, 1)
    heat = Image.fromarray(_colorize(norm))
    if s != 512:
        heat = heat.resize((512, 512), Image.Resampling.NEAREST if s < 256 else Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    heat.save(buf, format="PNG")
    return {
        "analyzed_size": s,
        "hf_energy_ratio": round(hf_ratio, 6),
        "hf_energy_percent": round(hf_ratio * 100, 4),
        "spectral_spikes": spike_count,
        "mean_log_magnitude": round(float(logmag.mean()), 4),
    }, base64.b64encode(buf.getvalue()).decode()


def _ai_index_from_id2label(id2label: dict) -> int:
    for idx_k, lbl in (id2label or {}).items():
        low = str(lbl).lower()
        if any(tag in low for tag in ("artificial", "fake", "ai", "sdxl", "generated", "synthetic")):
            return int(idx_k)
    return 0


@torch.inference_mode()
def _classify_image_neural(
    rgb_img: Image.Image,
    mode: str,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
    release_after: bool = True,
) -> Tuple[Optional[float], List[dict]]:
    """Run one (fast) or two (max) pretrained ViT/Swin AI-image detectors."""
    repos = config.IMAGE_CLASSIFIERS[mode]
    per_model: List[dict] = []
    with manager.inference_lock:
        try:
            deadline = time.time() + config.ANALYSIS_TIMEOUT_SECONDS
            for idx, repo in enumerate(repos):
                check_deadline(deadline, cancelled)
                log.info("[Image Classifier] Model %d/%d (%s)...", idx + 1, len(repos), repo.split("/")[-1])
                if progress:
                    progress(idx, len(repos), "classifying")
                try:
                    res = manager.get_image_classifier(repo)
                    inputs = res.processor(images=rgb_img, return_tensors="pt")
                    inputs = {
                        k: v.to(device=res.device, dtype=next(res.model.parameters()).dtype)
                        if v.is_floating_point()
                        else v.to(device=res.device)
                        for k, v in inputs.items()
                    }
                    logits = res.model(**inputs).logits[0].float()
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    ai_idx = _ai_index_from_id2label(getattr(res.model.config, "id2label", {}))
                    p_ai = float(probs[ai_idx]) * 100.0
                    per_model.append({
                        "model": repo,
                        "ai_probability": round(p_ai, 1),
                        "device": res.device,
                        "dtype": res.dtype,
                    })
                except Exception as exc:
                    log.warning("Image classifier %s failed: %r", repo, exc)
            if progress:
                progress(len(repos), len(repos), "finalizing")
        finally:
            if release_after:
                manager.release_all()

    if not per_model:
        return None, []
    if len(per_model) == 1:
        return per_model[0]["ai_probability"], per_model
    probs = [m["ai_probability"] for m in per_model]
    ensemble = 0.60 * probs[0] + 0.40 * probs[1]
    if max(probs) >= 88.0:
        ensemble = max(ensemble, 0.75 * max(probs) + 0.25 * min(probs))
    return round(ensemble, 1), per_model


def analyze_image(
    data: bytes,
    filename: str = "",
    mode: str = config.DEFAULT_MODE,
    enable_vlm: bool = False,
    gemini_api_key: Optional[str] = None,
    lang: str = "tr",
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
    release_after: bool = True,
) -> dict:
    mode = config.normalize_mode(mode)
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:
        raise ValueError(f"invalid_image: {exc}") from exc

    full_rgb = ImageOps.exif_transpose(img).convert("RGB")
    meta, texts = _collect_metadata(img, data)
    signatures = _find_signatures(texts)

    # 1) Auto-crop uniform black/dark letterbox bars (>10% border) before ViT/FFT/UI analysis
    work_rgb, letterbox_info = crop_letterbox_bars(full_rgb)
    cw, ch = work_rgb.width, work_rgb.height
    tiny_image = min(cw, ch) < config.MIN_IMAGE_SIDE
    low_res = min(cw, ch) < config.LOW_RES_IMAGE_SIDE
    low_conf = tiny_image

    # 2) Pure-UI vs. Photographic/Video-Frame Screenshot Check + Grayscale Check + 2D FFT + ELA
    local_is_ui, ui_metrics = detect_screenshot_or_ui(work_rgb, img.format, meta, signatures)
    is_grayscale_archival, grayscale_info = _detect_grayscale_archival(work_rgb)
    is_ui_screenshot = local_is_ui
    fft, spectrum_b64 = _fft_analysis(work_rgb)
    ela = _ela_analysis(work_rgb)

    forensic_score = 45.0
    reasons: List[dict] = []
    warnings: List[dict] = []
    strong = [s for s in signatures if s["strong"]]
    weak = [s for s in signatures if not s["strong"]]

    if letterbox_info["cropped"]:
        warnings.append(warning_payload("letterbox_cropped"))
        reasons.append(L(
            f"Video/ekran kenar bantları otomatik kırpıldı ({full_rgb.width}×{full_rgb.height} → iç sahne {cw}×{ch}).",
            f"Letterbox borders auto-cropped ({full_rgb.width}×{full_rgb.height} → interior scene {cw}×{ch}).",
        ))

    if strong:
        forensic_score = 96.0
        names = ", ".join(sorted({s["keyword"] for s in strong}))
        reasons.append(L(
            f"Metaveride kesin yapay zekâ/üretici imzası bulundu: {names}.",
            f"Explicit AI generator / provenance signature found in metadata: {names}.",
        ))
    elif weak:
        forensic_score += 35.0
        names = ", ".join(sorted({s["source"] for s in weak}))
        reasons.append(L(
            f"Üretim istemi/parametre alanları bulundu ({names}); Stable Diffusion/ComfyUI çıktılarında yaygındır.",
            f"Generation prompt/parameter fields found ({names}); typical of Stable Diffusion / ComfyUI.",
        ))

    if meta["camera_detected"]:
        forensic_score -= 28.0
        cam = " ".join(filter(None, [meta["camera"].get("Make"), meta["camera"].get("Model")]))
        reasons.append(L(
            f"Kamera EXIF verisi mevcut ({cam}); gerçek fotoğraf lehine destekleyici sinyal.",
            f"Camera EXIF metadata present ({cam}); supporting signal for a real photograph.",
        ))
    elif local_is_ui:
        forensic_score = 32.0
        reasons.append(L(
            f"Düz renkli dijital arayüz/tablo dokusu algılandı (merkez düz piksel oranı %{ui_metrics['center_flat_pixel_ratio'] * 100:.1f}, "
            f"eksen hizalı keskin çizgi oranı %{ui_metrics['axis_aligned_edge_ratio'] * 100:.1f}, {ui_metrics['grid_line_count']} ızgara çizgisi).",
            f"Flat digital UI/table geometry detected (central flat-color ratio {ui_metrics['center_flat_pixel_ratio'] * 100:.1f}%, "
            f"axis-aligned sharp edge ratio {ui_metrics['axis_aligned_edge_ratio'] * 100:.1f}%, {ui_metrics['grid_line_count']} grid lines).",
        ))
    elif not meta["has_exif"] and not signatures:
        reasons.append(L(
            "EXIF metaverisi yok (WhatsApp/sosyal medya veya video ekran görüntüsü metaveriyi içermez; görsel sınıflandırıcı kullanıldı).",
            "No EXIF metadata (WhatsApp/social media or video-frame capture lacks camera EXIF; visual classifier used).",
        ))

    if ela["splicing_suspect"] and not local_is_ui:
        forensic_score += 14.0
        reasons.append(L(
            f"JPEG ELA (Hata Seviyesi Analizi) bölgesel sıkıştırma uyumsuzluğu saptadı (kontrast {ela['regional_contrast']:.1f}×, p95={ela['ela_p95']:.1f}); montaj/meme katmanı izi olabilir.",
            f"JPEG ELA (Error Level Analysis) detected regional compression disparity (contrast {ela['regional_contrast']:.1f}×, p95={ela['ela_p95']:.1f}); possible pasted/composited meme region.",
        ))
    elif ela["heavy_recompression"]:
        reasons.append(L(
            f"JPEG ELA yoğun yeniden sıkıştırma izi (ort. ELA {ela['ela_mean']:.2f}, bölgesel kontrast {ela['regional_contrast']:.2f}×).",
            f"JPEG ELA indicates heavy re-compression (mean ELA {ela['ela_mean']:.2f}, regional contrast {ela['regional_contrast']:.2f}×).",
        ))
    else:
        reasons.append(L(
            f"JPEG ELA hata seviyesi dengeli (ort. {ela['ela_mean']:.2f}, bölgesel kontrast {ela['regional_contrast']:.2f}×).",
            f"JPEG ELA error level is uniform (mean {ela['ela_mean']:.2f}, regional contrast {ela['regional_contrast']:.2f}×).",
        ))

    spikes = fft["spectral_spikes"]
    hf = fft["hf_energy_ratio"]
    if spikes >= 12 and not local_is_ui:
        forensic_score += 10.0
        reasons.append(L(
            f"2B FFT yüksek frekans bandında {spikes} izole spektral tepe saptandı.",
            f"2D FFT detected {spikes} isolated spectral peaks in the high-frequency band.",
        ))
    if hf < 0.0005 and not local_is_ui:
        forensic_score += 6.0
    reasons.append(L(
        f"2B FFT yüksek frekans enerji oranı: %{fft['hf_energy_percent']}.",
        f"2D FFT high-frequency energy ratio: {fft['hf_energy_percent']}%.",
    ))
    forensic_score = round(max(0.0, min(100.0, forensic_score)), 1)

    eff_cls_mode = "fast" if local_is_ui else mode
    neural_pct, model_details = _classify_image_neural(
        work_rgb, mode=eff_cls_mode, progress=progress, cancelled=cancelled, release_after=release_after
    )

    if tiny_image:
        warnings.append(warning_payload("low_confidence_image"))

    raw_neural_pct = neural_pct
    if neural_pct is not None:
        raw_fused = calibration.fuse_scores(neural_pct, forensic_score)
        if strong:
            raw_fused = round(max(raw_fused, 90.0), 1)
        mdl_summary = ", ".join(f"{m['model'].split('/')[-1]}: %{m['ai_probability']}" for m in model_details)
    else:
        warnings.append(warning_payload("classifier_unavailable"))
        raw_fused = forensic_score
        mdl_summary = "unavailable"

    # 3) Optional Hybrid VLM Semantic Deep Analysis Layer
    vlm_report: Optional[dict] = None
    vlm_overrode_guardrail = False
    archival_guardrail_active = False
    if enable_vlm:
        if progress:
            progress(1, 2, "vlm_semantic")
        vlm_report = vlm_analyzer.analyze_image_with_vlm(
            work_rgb,
            api_key=gemini_api_key,
            lang=lang,
            context_hint="image",
        )
        if not vlm_report.get("used") and vlm_report.get("warning_payload"):
            warnings.insert(0, vlm_report["warning_payload"])

    vlm_used = bool(vlm_report and vlm_report.get("used"))
    low_res_warn = build_low_res_warning(cw, ch) if low_res else None

    if vlm_used and vlm_report is not None:
        sem_pct = vlm_report["semantic_ai_probability"]
        vlm_cat = vlm_report["category"]
        fused_pct, override_block = vlm_analyzer.fuse_vlm_with_local_image(
            raw_fused,
            vlm_report,
            low_resolution=low_res,
            letterbox_cropped=letterbox_info["cropped"],
            high_compression_or_ela=(ela["splicing_suspect"] or ela["heavy_recompression"]),
            local_is_ui=local_is_ui,
        )
        if strong:
            fused_pct = round(max(fused_pct, 90.0), 1)

        if vlm_cat == "digital_ui_screenshot" and not low_res:
            is_ui_screenshot = True
            low_conf = True
            verdict = SCREENSHOT_UI_VERDICT
        else:
            if is_ui_screenshot or low_res or override_block:
                vlm_overrode_guardrail = bool(is_ui_screenshot or low_res)
            is_ui_screenshot = False
            low_conf = False
            verdict = calibration.standardized_verdict(fused_pct, low_confidence=False)

        reasons.insert(
            0,
            L(
                f"Anlamsal Derin Analiz ({vlm_report['model']}) → %{sem_pct} anlamsal AI/manipülasyon olasılığı "
                f"({vlm_report['category_label']['tr']}; yerel piksel sinyali %{raw_fused} ile birleştirildi → %{fused_pct}).",
                f"Semantic Deep Analysis ({vlm_report['model']}) → {sem_pct}% semantic AI/manipulation probability "
                f"({vlm_report['category_label']['en']}; fused with local pixel signal {raw_fused}% → {fused_pct}%).",
            ),
        )
        for anom in reversed(vlm_report.get("anomalies", [])[:4]):
            reasons.insert(1, anom)
        if low_res:
            reasons.append(
                L(
                    f"Bilgi notu: Görsel çözünürlüğü düşük ({cw}×{ch} < 300px) olduğu için nihai kararda VLM anlamsal analizi birincil otorite olarak kullanıldı.",
                    f"Info note: Because image resolution is low ({cw}×{ch} < 300px), VLM semantic analysis was given primary authority for the final verdict.",
                )
            )
    else:
        # Local-only decision path (VLM is OFF or fell back cleanly)
        if is_ui_screenshot:
            fused_pct = round(min(42.0, 28.0 + 0.14 * raw_fused), 1)
            low_conf = True
            verdict = SCREENSHOT_UI_VERDICT
            warnings.insert(0, {"key": "ui_screenshot", "label": SCREENSHOT_UI_WARNING})
            reasons.insert(0, SCREENSHOT_UI_WARNING)
            if raw_neural_pct is not None:
                reasons.insert(
                    1,
                    L(
                        f"Ham fotoğraf sınıflandırıcı çıktısı (%{raw_neural_pct}) dijital arayüz/ızgara kenarları nedeniyle yanlış pozitif eğilimlidir ve belirsiz banda çekilmiştir (%{fused_pct}).",
                        f"Raw photo-classifier output ({raw_neural_pct}%) is prone to false positives on digital UI/grid edges and was dampened to the uncertain band ({fused_pct}%).",
                    ),
                )
        elif low_res and not strong:
            fused_pct = round(min(54.0, max(38.0, 38.0 + 0.16 * raw_fused)), 1)
            low_conf = True
            verdict = LOW_RES_VERDICT
            if low_res_warn:
                warnings.insert(0, {"key": "low_resolution", "label": low_res_warn})
                reasons.insert(0, low_res_warn)
        elif (
            is_grayscale_archival
            and not strong
            and not ela["splicing_suspect"]
            and ela["regional_contrast"] < 3.5
            and fft["hf_energy_percent"] > 8.0
            and raw_fused >= config.BAND_HYBRID_MAX
        ):
            # Manipulation-safe grayscale archival guardrail (VLM-Off only):
            # Pulls extreme ViT false positives on vintage B&W/radar footage into the Uncertain band (42-55%),
            # while preserving full sensitivity whenever ELA splicing (>=3.5x) or low-FFT synthetic smoothing (<1.5%) occurs.
            archival_guardrail_active = True
            fused_pct = round(min(55.0, max(42.0, 42.0 + 0.14 * (raw_fused - 60.0))), 1)
            verdict = calibration.standardized_verdict(fused_pct, low_confidence=False)
            warnings.insert(0, {"key": "archival_grayscale", "label": ARCHIVAL_GRAYSCALE_WARNING})
            reasons.insert(0, ARCHIVAL_GRAYSCALE_WARNING)
            if neural_pct is not None:
                reasons.insert(
                    1,
                    L(
                        f"Ham nöral piksel sınıflandırıcı ({mdl_summary}; yerel füzyon %{raw_fused}) siyah-beyaz/analog grenli arşiv görüntüsünde yanlış pozitif eğilimli olduğu için Belirsiz banda (%{fused_pct}) dengelendi.",
                        f"Raw neural pixel classifier ({mdl_summary}; local fusion {raw_fused}%) is prone to false positives on grayscale/analog archival grain and was dampened to the Uncertain band ({fused_pct}%).",
                    ),
                )
        else:
            fused_pct = raw_fused
            if neural_pct is not None:
                reasons.insert(
                    0,
                    L(
                        f"Nöral görsel sınıflandırıcı ({mdl_summary}) → %{neural_pct} AI olasılığı "
                        f"(%85 Nöral + %15 Adli = %{fused_pct}).",
                        f"Neural image classifier ({mdl_summary}) → {neural_pct}% AI probability "
                        f"(85% Neural + 15% Forensics = {fused_pct}%).",
                    ),
                )
            verdict = calibration.standardized_verdict(fused_pct, low_confidence=low_conf)

    warnings.append(warning_payload("heuristic_only"))

    return {
        "filename": filename,
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "is_screenshot_or_ui": is_ui_screenshot,
        "screenshot_warning": SCREENSHOT_UI_WARNING if is_ui_screenshot else None,
        "low_resolution": low_res,
        "low_resolution_warning": low_res_warn if (low_res and not vlm_used) else None,
        "archival_grayscale": grayscale_info,
        "archival_guardrail_active": archival_guardrail_active,
        "archival_warning": ARCHIVAL_GRAYSCALE_WARNING if archival_guardrail_active else None,
        "letterbox_crop": letterbox_info,
        "ui_forensics": ui_metrics,
        "ui_guardrail_overridden_by_vlm": vlm_overrode_guardrail,
        "vlm": vlm_report,
        "low_confidence": low_conf,
        "ai_probability": None if low_conf else fused_pct,
        "ai_signal_score": fused_pct,
        "neural_score": fused_pct if (is_ui_screenshot or (low_res and not vlm_used) or archival_guardrail_active) else neural_pct,
        "raw_neural_score": raw_neural_pct,
        "heuristic_score": forensic_score,
        "vlm_semantic_score": vlm_report["semantic_ai_probability"] if vlm_used and vlm_report else None,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "models": model_details,
        "image": {
            "width": img.width,
            "height": img.height,
            "analyzed_width": cw,
            "analyzed_height": ch,
            "format": img.format,
            "mode": img.mode,
            "size_bytes": len(data),
        },
        "metadata": {**meta, "ai_signatures": signatures},
        "ela": ela,
        "fft": fft,
        "spectrum_png_base64": spectrum_b64,
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
    }