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
      and isolated spectral spike detection.
"""
from __future__ import annotations

import base64
import io
import logging
import re
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import ExifTags, Image, ImageOps

import time

from core import calibration, config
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
    # Weighted ensemble: Organika/sdxl-detector handles modern diffusion/SDXL/Flux strongly,
    # umm-maybe/AI-image-detector complements with Midjourney/GAN/classic diffusion coverage.
    probs = [m["ai_probability"] for m in per_model]
    ensemble = 0.60 * probs[0] + 0.40 * probs[1]
    # If either specialized detector fires with very high confidence (>88%), prevent dilution
    if max(probs) >= 88.0:
        ensemble = max(ensemble, 0.75 * max(probs) + 0.25 * min(probs))
    return round(ensemble, 1), per_model


def analyze_image(
    data: bytes,
    filename: str = "",
    mode: str = config.DEFAULT_MODE,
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

    rgb = ImageOps.exif_transpose(img).convert("RGB")
    low_conf = min(rgb.width, rgb.height) < config.MIN_IMAGE_SIDE

    meta, texts = _collect_metadata(img, data)
    signatures = _find_signatures(texts)
    fft, spectrum_b64 = _fft_analysis(img)

    # Supporting forensic score (15% weight)
    forensic_score = 45.0
    reasons: List[dict] = []
    strong = [s for s in signatures if s["strong"]]
    weak = [s for s in signatures if not s["strong"]]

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
    elif not meta["has_exif"] and not signatures:
        reasons.append(L(
            "EXIF metaverisi yok (WhatsApp/sosyal medya sıkıştırması metaveriyi siler; nöral sınıflandırıcı birincil sinyal olarak kullanıldı).",
            "No EXIF metadata (WhatsApp/social media strips metadata; neural classifier used as primary signal).",
        ))

    spikes = fft["spectral_spikes"]
    hf = fft["hf_energy_ratio"]
    if spikes >= 12:
        forensic_score += 10.0
        reasons.append(L(
            f"2B FFT yüksek frekans bandında {spikes} izole spektral tepe saptandı.",
            f"2D FFT detected {spikes} isolated spectral peaks in the high-frequency band.",
        ))
    if hf < 0.0005:
        forensic_score += 6.0
    reasons.append(L(
        f"2B FFT yüksek frekans enerji oranı: %{fft['hf_energy_percent']}.",
        f"2D FFT high-frequency energy ratio: {fft['hf_energy_percent']}%.",
    ))
    forensic_score = round(max(0.0, min(100.0, forensic_score)), 1)

    neural_pct, model_details = _classify_image_neural(
        rgb, mode=mode, progress=progress, cancelled=cancelled, release_after=release_after
    )

    warnings: List[dict] = []
    if low_conf:
        warnings.append(warning_payload("low_confidence_image"))

    if neural_pct is not None:
        fused_pct = calibration.fuse_scores(neural_pct, forensic_score)
        if strong:
            fused_pct = round(max(fused_pct, 90.0), 1)
        mdl_summary = ", ".join(f"{m['model'].split('/')[-1]}: %{m['ai_probability']}" for m in model_details)
        reasons.insert(
            0,
            L(
                f"Nöral görsel sınıflandırıcı ({mdl_summary}) → %{neural_pct} AI olasılığı "
                f"(%85 Nöral + %15 Adli = %{fused_pct}).",
                f"Neural image classifier ({mdl_summary}) → {neural_pct}% AI probability "
                f"(85% Neural + 15% Forensics = {fused_pct}%).",
            ),
        )
    else:
        warnings.append(warning_payload("classifier_unavailable"))
        fused_pct = forensic_score

    warnings.append(warning_payload("heuristic_only"))
    verdict = calibration.standardized_verdict(fused_pct, low_confidence=low_conf)

    return {
        "filename": filename,
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "low_confidence": low_conf,
        "ai_probability": None if low_conf else fused_pct,
        "ai_signal_score": fused_pct,
        "neural_score": neural_pct,
        "heuristic_score": forensic_score,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "models": model_details,
        "image": {
            "width": img.width,
            "height": img.height,
            "format": img.format,
            "mode": img.mode,
            "size_bytes": len(data),
        },
        "metadata": {**meta, "ai_signatures": signatures},
        "fft": fft,
        "spectrum_png_base64": spectrum_b64,
        "verdict": verdict,
        "reasons": reasons,
        "warnings": warnings,
    }
