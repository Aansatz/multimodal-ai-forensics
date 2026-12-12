"""Fast & CPU-Safe Video Deepfake & AI-Video Forensics (`backend/analyzers/video_forensics.py`).

Accepts `.mp4`, `.mov`, `.webm`, `.mkv` (<= 50 MB) with strict CPU speed & RAM guardrails:
  1) Container metadata & stream tag inspection for AI video generators
     (`Sora`, `Runway`, `Kling`, `Pika`, `Luma`, `Veo`, `HeyGen`, `C2PA`).
  2) Direct timestamp keyframe seeking via `cv2.VideoCapture` (3 frames in Fast Mode,
     at most 5 frames in Max Accuracy Mode — never decodes every frame), downscaled to
     max 512px on the longest edge, scored via ViT/Swin + 2D FFT (`torch.float32` on CPU).
  3) Sequential memory cleanup (`manager.release_all()` -> `del; gc.collect()`) BEFORE
     extracting at most the first 15 seconds of audio at 16 kHz mono and running the
     Audio Deepfake & Mel-Spectrogram engine (gracefully skipped if silent/absent).
  4) Strict 45-second timeout guard with partial-result fallback and per-step terminal logs.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import re
import subprocess
import tempfile
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image

from analyzers import audio_forensics, image_forensics
from core import calibration, config
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import CancelledError, manager

log = logging.getLogger("analyzers.video")

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi"}

AI_VIDEO_SIGNATURES: List[Tuple[bytes, str]] = [
    (b"sora", "OpenAI Sora"),
    (b"runway", "Runway Gen-2/Gen-3"),
    (b"runwayml", "RunwayML"),
    (b"kling", "Kling AI"),
    (b"kuaishou", "Kling / Kuaishou"),
    (b"pika.art", "Pika Labs"),
    (b"pikalabs", "Pika Labs"),
    (b"lumalabs", "Luma Dream Machine"),
    (b"dream machine", "Luma Dream Machine"),
    (b"google veo", "Google Veo"),
    (b"veo-", "Google Veo"),
    (b"heygen", "HeyGen"),
    (b"synthesia", "Synthesia"),
    (b"d-id", "D-ID"),
    (b"hailuo", "Hailuo / MiniMax"),
    (b"trainedalgorithmicmedia", "IPTC/C2PA AI Media"),
    (b"c2pa", "C2PA Content Credentials"),
]


def _probe_container_and_ffmpeg_info(video_path: str, raw_bytes: bytes) -> Tuple[dict, List[dict]]:
    """Inspect binary container header/tail boxes + ffmpeg stream tags for AI generator markers."""
    # Scan first 2 MB + last 2 MB (MP4 `moov/udta/meta/uuid` boxes often sit at the end of the file)
    head_tail = raw_bytes[: 2 * 1024 * 1024]
    if len(raw_bytes) > 2 * 1024 * 1024:
        head_tail = head_tail + b"\n" + raw_bytes[-2 * 1024 * 1024 :]
    low_bin = head_tail.lower()

    found: List[dict] = []
    seen = set()
    for needle, label in AI_VIDEO_SIGNATURES:
        # Require word-like boundary for short markers like `sora` or `c2pa` so random binary bytes don't collide
        if len(needle) <= 5:
            pat = re.compile(rb"(?<![a-z0-9])" + re.escape(needle) + rb"(?![a-z0-9])")
            hit = pat.search(low_bin) is not None
        else:
            hit = needle in low_bin
        if hit and label not in seen:
            seen.add(label)
            found.append({"generator": label, "keyword": needle.decode("ascii", "ignore"), "source": "container"})

    ff_duration: Optional[float] = None
    has_audio_stream = False
    tags: Dict[str, str] = {}
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", video_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
        stderr_txt = proc.stderr.decode("utf-8", errors="ignore")
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_txt)
        if m_dur:
            ff_duration = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        if re.search(r"Stream\s+#\d+:\d+.*:\s*Audio:", stderr_txt):
            has_audio_stream = True

        for key in ("encoder", "title", "comment", "artist", "handler_name", "software"):
            mk = re.search(rf"^\s*{key}\s*:\s*(.+)$", stderr_txt, re.I | re.M)
            if mk:
                val = mk.group(1).strip()[:160]
                tags[key] = val
                vlow = val.lower().encode("utf-8", "ignore")
                for needle, label in AI_VIDEO_SIGNATURES:
                    if needle in vlow and label not in seen:
                        seen.add(label)
                        found.append({"generator": label, "keyword": needle.decode("ascii", "ignore"), "source": f"tag:{key}"})
    except Exception as exc:
        log.debug("ffmpeg metadata probe note: %r", exc)

    return {
        "ff_duration": ff_duration,
        "has_audio_stream": has_audio_stream,
        "tags": tags,
    }, found


def _downscale_bgr_to_pil(frame_bgr: np.ndarray, max_side: int = 512) -> Image.Image:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        frame_bgr = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _seek_keyframes(
    video_path: str,
    n_target: int,
    ff_duration: Optional[float],
) -> Tuple[List[Tuple[float, Image.Image]], dict]:
    """Seek directly to `n_target` evenly spaced timestamps without decoding intermediate frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("invalid_video: OpenCV could not open container")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= fps <= 240.0):
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if frame_count > 0:
            duration = frame_count / fps
        elif ff_duration and ff_duration > 0:
            duration = ff_duration
            frame_count = max(1, int(round(duration * fps)))
        else:
            duration = 0.0

        frames_out: List[Tuple[float, Image.Image]] = []
        if frame_count >= n_target and frame_count >= 6:
            # Sample interior positions (8% .. 92%) to avoid pure black fade-in / fade-out frames
            lo = max(0, int(round(0.08 * (frame_count - 1))))
            hi = min(frame_count - 1, int(round(0.92 * (frame_count - 1))))
            if hi <= lo:
                lo, hi = 0, frame_count - 1
            indices = np.unique(np.round(np.linspace(lo, hi, n_target)).astype(int))
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok and bgr is not None and bgr.size > 0:
                    ts = round(int(idx) / fps, 2)
                    frames_out.append((ts, _downscale_bgr_to_pil(bgr, config.VIDEO_MAX_FRAME_SIDE)))
        else:
            # Very short clip or unknown frame_count: seek by millisecond timestamps or read sparse steps
            dur_est = max(0.5, ff_duration or duration or 2.0)
            timestamps = np.linspace(0.1 * dur_est, 0.88 * dur_est, n_target)
            for ts in timestamps:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(ts * 1000.0))
                ok, bgr = cap.read()
                if ok and bgr is not None and bgr.size > 0:
                    if orig_w == 0:
                        orig_h, orig_w = bgr.shape[:2]
                    frames_out.append((round(float(ts), 2), _downscale_bgr_to_pil(bgr, config.VIDEO_MAX_FRAME_SIDE)))
                if len(frames_out) >= n_target:
                    break
    finally:
        cap.release()

    # Fallback via ffmpeg single-frame seek if OpenCV lacked codec support (e.g. AV1/VP9 build)
    if not frames_out:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        dur_est = max(0.5, ff_duration or 2.0)
        for ts in np.linspace(0.1 * dur_est, 0.85 * dur_est, n_target):
            proc = subprocess.run(
                [
                    ffmpeg_exe, "-y", "-ss", f"{ts:.2f}", "-i", video_path,
                    "-frames:v", "1", "-vf", f"scale='min({config.VIDEO_MAX_FRAME_SIDE},iw)':-2",
                    "-f", "image2pipe", "-vcodec", "png", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                im = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
                if orig_w == 0:
                    orig_w, orig_h = im.size
                frames_out.append((round(float(ts), 2), im))

    if not frames_out:
        raise ValueError("invalid_video: no decodable video frames found")

    video_meta = {
        "width": orig_w or frames_out[0][1].width,
        "height": orig_h or frames_out[0][1].height,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_seconds": round(ff_duration or duration or (frames_out[-1][0] + 0.1), 2),
        "sampled_keyframes": len(frames_out),
        "downscaled_max_side": config.VIDEO_MAX_FRAME_SIDE,
    }
    return frames_out, video_meta


@torch.inference_mode()
def _score_keyframes_sequential(
    frames: List[Tuple[float, Image.Image]],
    mode: str,
    deadline: float,
    progress: Optional[ProgressCb],
    cancelled: Optional[CancelCb],
) -> Tuple[List[dict], List[str], bool]:
    """Score downscaled keyframes sequentially: FFT first, then ViT model(s) one model at a time, then release RAM."""
    n_f = len(frames)
    repos = config.IMAGE_CLASSIFIERS[mode]
    per_frame_model_probs: List[List[float]] = [[] for _ in range(n_f)]
    models_used: List[str] = []
    partial_timeout = False

    # Precompute lightweight 2D FFT spectrum + JPEG preview thumbnail per frame
    fft_infos = []
    thumbs_b64 = []
    spectra_b64 = []
    for fi, (ts, pil_im) in enumerate(frames):
        if cancelled and cancelled():
            raise CancelledError()
        fft_meta, spec_b64 = image_forensics._fft_analysis(pil_im)
        fft_infos.append(fft_meta)
        spectra_b64.append(spec_b64)
        tbuf = io.BytesIO()
        thumb = pil_im.copy()
        thumb.thumbnail((280, 280), Image.Resampling.BILINEAR)
        thumb.save(tbuf, format="JPEG", quality=82)
        thumbs_b64.append(base64.b64encode(tbuf.getvalue()).decode("ascii"))

    # Run each image classifier across all sampled frames before unloading (`del; gc.collect()`)
    with manager.inference_lock:
        try:
            for mi, repo in enumerate(repos):
                if cancelled and cancelled():
                    raise CancelledError()
                if mi > 0 and time.time() > deadline - 16.0:
                    log.warning("Skipping secondary ViT model to preserve 45s video timeout budget.")
                    partial_timeout = True
                    break
                res = manager.get_image_classifier(repo)
                models_used.append(repo)
                ai_idx = image_forensics._ai_index_from_id2label(getattr(res.model.config, "id2label", {}))
                param_dtype = next(res.model.parameters()).dtype
                short_m = repo.split("/")[-1]

                for fi, (ts, pil_im) in enumerate(frames):
                    if cancelled and cancelled():
                        raise CancelledError()
                    if time.time() > deadline - 3.0:
                        partial_timeout = True
                        break
                    log.info("[%s] Frame %d/%d (t=%.2fs)...", short_m, fi + 1, n_f, ts)
                    if progress:
                        progress(mi * n_f + fi, len(repos) * n_f + 1, "video_frames")
                    inputs = res.processor(images=pil_im, return_tensors="pt")
                    inputs = {
                        k: v.to(device=res.device, dtype=param_dtype)
                        if v.is_floating_point()
                        else v.to(device=res.device)
                        for k, v in inputs.items()
                    }
                    logits = res.model(**inputs).logits[0].float()
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    per_frame_model_probs[fi].append(round(float(probs[ai_idx]) * 100.0, 1))
                # Immediately unload image model before next model or audio step!
                manager.release_all()
        finally:
            manager.release_all()

    frame_reports: List[dict] = []
    for fi, (ts, pil_im) in enumerate(frames):
        m_probs = per_frame_model_probs[fi]
        if len(m_probs) >= 2:
            neural_p = 0.60 * m_probs[0] + 0.40 * m_probs[1]
            if max(m_probs) >= 88.0:
                neural_p = max(neural_p, 0.75 * max(m_probs) + 0.25 * min(m_probs))
        elif len(m_probs) == 1:
            neural_p = m_probs[0]
        else:
            neural_p = 45.0

        fft_m = fft_infos[fi]
        forensic_p = 45.0 + (10.0 if fft_m["spectral_spikes"] >= 12 else 0.0) + (6.0 if fft_m["hf_energy_ratio"] < 0.0005 else 0.0)
        fused_f = calibration.fuse_scores(neural_p, forensic_p)
        frame_reports.append({
            "index": fi + 1,
            "timestamp_sec": ts,
            "width": pil_im.width,
            "height": pil_im.height,
            "neural_score": round(neural_p, 1),
            "ai_probability": fused_f,
            "verdict": calibration.standardized_verdict(fused_f, low_confidence=False),
            "hf_energy_percent": fft_m["hf_energy_percent"],
            "spectral_spikes": fft_m["spectral_spikes"],
            "thumbnail_jpeg_base64": thumbs_b64[fi],
            "spectrum_png_base64": spectra_b64[fi],
        })

    return frame_reports, models_used, partial_timeout


def _extract_and_analyze_video_audio(
    video_path: str,
    has_audio_hint: bool,
    mode: str,
    deadline: float,
    progress: Optional[ProgressCb],
    cancelled: Optional[CancelCb],
) -> Tuple[dict, bool]:
    """Extract at most the first 15s of audio at 16 kHz mono and run Audio Deepfake forensics."""
    if not has_audio_hint:
        return {"available": False, "analyzed_seconds": 0.0, "reason": "no_audio_stream"}, False

    remaining = deadline - time.time()
    if remaining < 6.5:
        log.warning("Skipping video audio track because only %.1fs remain before 45s timeout guard.", remaining)
        return {"available": False, "analyzed_seconds": 0.0, "reason": "timeout_budget"}, True

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        out_wav = video_path + "_15s.wav"
        cap_sec = min(config.VIDEO_AUDIO_MAX_SECONDS, max(3.0, remaining - 3.0))
        log.info("[Video Audio] Extracting first %.0fs at 16 kHz mono...", cap_sec)
        if progress:
            progress(0, 1, "video_audio")
        proc = subprocess.run(
            [
                ffmpeg_exe, "-y", "-i", video_path,
                "-t", f"{cap_sec:.1f}", "-vn", "-ac", "1", "-ar", str(config.AUDIO_SR),
                "-f", "wav", out_wav,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(4, int(remaining - 2)),
            check=False,
        )
        if proc.returncode != 0 or not os.path.exists(out_wav):
            return {"available": False, "analyzed_seconds": 0.0, "reason": "no_audio_stream"}, False

        y, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        dur = len(y) / float(sr or config.AUDIO_SR)
        rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
        if dur < config.MIN_AUDIO_SECONDS or rms < 6e-4:
            return {
                "available": False,
                "analyzed_seconds": round(dur, 2),
                "reason": "silent_or_too_short",
            }, False

        with open(out_wav, "rb") as f:
            wav_bytes = f.read()

        # Run existing Audio Deepfake engine (automatically frees Wav2Vec2 in its `finally` block!)
        aud_rep = audio_forensics.analyze_audio(
            wav_bytes,
            filename="video_audio_15s.wav",
            mode="fast" if remaining < 15.0 else mode,
            progress=None,
            cancelled=cancelled,
        )
        return {
            "available": True,
            "capped_at_15s": True,
            "analyzed_seconds": aud_rep["duration_seconds"],
            "ai_probability": aud_rep["ai_probability"],
            "neural_score": aud_rep["neural_score"],
            "heuristic_score": aud_rep["heuristic_score"],
            "verdict": aud_rep["verdict"],
            "mel_spectrogram_png_base64": aud_rep["mel_spectrogram_png_base64"],
            "acoustic": aud_rep["acoustic"],
            "model": aud_rep.get("model"),
        }, False
    except CancelledError:
        raise
    except Exception as exc:
        log.warning("Video audio analysis skipped cleanly: %r", exc)
        return {"available": False, "analyzed_seconds": 0.0, "reason": str(exc)[:140]}, False
    finally:
        manager.release_all()


def analyze_video(
    data: bytes,
    filename: str = "video.mp4",
    mode: str = config.DEFAULT_MODE,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    if len(data) > config.MAX_VIDEO_BYTES:
        raise ValueError("video_too_large")
    if not data:
        raise ValueError("empty_input")

    ext = os.path.splitext((filename or "").lower())[1] or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        raise ValueError(f"unsupported_file: {ext}")

    t0 = time.time()
    deadline = t0 + config.VIDEO_TIMEOUT_SECONDS
    n_keyframes = config.VIDEO_KEYFRAMES[mode]

    with tempfile.TemporaryDirectory() as tmpdir:
        vpath = os.path.join(tmpdir, f"clip{ext}")
        with open(vpath, "wb") as f:
            f.write(data)

        container_info, ai_sigs = _probe_container_and_ffmpeg_info(vpath, data)
        keyframes, video_meta = _seek_keyframes(vpath, n_keyframes, container_info["ff_duration"])

        # Step 1: Visual Keyframe Forensics -> unloads ViT/Swin models immediately when done
        frame_reports, vis_models, vis_partial = _score_keyframes_sequential(
            keyframes, mode=mode, deadline=deadline, progress=progress, cancelled=cancelled
        )

        # Step 2: Audio Track Forensics (first <=15s @ 16 kHz mono) -> unloads Wav2Vec2 immediately
        audio_summary, aud_partial = _extract_and_analyze_video_audio(
            vpath,
            has_audio_hint=container_info["has_audio_stream"],
            mode=mode,
            deadline=deadline,
            progress=progress,
            cancelled=cancelled,
        )

    if progress:
        progress(1, 1, "finalizing")

    frame_scores = [fr["ai_probability"] for fr in frame_reports]
    frame_neurals = [fr["neural_score"] for fr in frame_reports]
    vis_peak = max(frame_scores)
    vis_mean = sum(frame_scores) / len(frame_scores)
    visual_ai_pct = round(0.55 * vis_peak + 0.45 * vis_mean, 1)
    visual_neural_pct = round(0.55 * max(frame_neurals) + 0.45 * (sum(frame_neurals) / len(frame_neurals)), 1)

    warnings: List[dict] = []
    reasons: List[dict] = []

    if ai_sigs:
        gen_names = ", ".join(s["generator"] for s in ai_sigs)
        reasons.append(L(
            f"Video konteyner metaverisinde AI video üretici imzası bulundu: {gen_names}.",
            f"AI video generator signature detected in container metadata: {gen_names}.",
        ))

    reasons.append(L(
        f"Görsel kare analizi ({len(frame_reports)} anahtar kare, en uzun kenar ≤512px): "
        f"tepe %{vis_peak:.1f} / ortalama %{vis_mean:.1f} → %{visual_ai_pct} görsel AI sinyali.",
        f"Visual keyframe analysis ({len(frame_reports)} keyframes, max side ≤512px): "
        f"peak {vis_peak:.1f}% / mean {vis_mean:.1f}% → {visual_ai_pct}% visual AI signal.",
    ))

    if audio_summary.get("available") and audio_summary.get("ai_probability") is not None:
        aud_p = float(audio_summary["ai_probability"])
        overall_pct = 0.70 * visual_ai_pct + 0.30 * aud_p
        if max(visual_ai_pct, aud_p) >= 85.0:
            overall_pct = max(overall_pct, 0.76 * max(visual_ai_pct, aud_p) + 0.24 * min(visual_ai_pct, aud_p))
        overall_pct = round(overall_pct, 1)
        combined_neural = round(0.70 * visual_neural_pct + 0.30 * float(audio_summary.get("neural_score") or aud_p), 1)
        if video_meta["duration_seconds"] > config.VIDEO_AUDIO_MAX_SECONDS:
            warnings.append(warning_payload("video_audio_capped"))
        reasons.append(L(
            f"Ses kanalı deepfake analizi ({audio_summary['analyzed_seconds']} sn @ 16 kHz): %{aud_p} AI ses sinyali.",
            f"Audio track deepfake analysis ({audio_summary['analyzed_seconds']}s @ 16 kHz): {aud_p}% AI voice signal.",
        ))
    else:
        overall_pct = visual_ai_pct
        combined_neural = visual_neural_pct
        warnings.append(warning_payload("video_no_audio"))

    # Strong deterministic generator provenance (`Sora`, `Runway`, `Veo`, `Kling`, `HeyGen`, etc.)
    strong_gen = [s for s in ai_sigs if s["keyword"] != "c2pa"]
    if strong_gen:
        overall_pct = round(max(overall_pct, 91.0), 1)

    if vis_partial or aud_partial:
        warnings.append(warning_payload("timeout_partial"))
    warnings.append(warning_payload("heuristic_only"))

    elapsed = round(time.time() - t0, 2)
    log.info(
        "Video analysis finished in %.2fs (%d frames, audio=%s) -> %.1f%% AI",
        elapsed, len(frame_reports), audio_summary.get("available"), overall_pct,
    )

    return {
        "filename": filename,
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "low_confidence": False,
        "ai_probability": overall_pct,
        "visual_ai_probability": visual_ai_pct,
        "audio_ai_probability": audio_summary.get("ai_probability") if audio_summary.get("available") else None,
        "neural_score": combined_neural,
        "heuristic_score": round(max(45.0, 95.0 if strong_gen else 48.0), 1),
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "verdict": calibration.standardized_verdict(overall_pct, low_confidence=False),
        "video": {
            **video_meta,
            "size_bytes": len(data),
            "container_tags": container_info["tags"],
            "ai_signatures": ai_sigs,
        },
        "models": {
            "visual_classifiers": vis_models,
            "audio_classifier": (audio_summary.get("model") or {}).get("repo_id"),
        },
        "frames": frame_reports,
        "audio_track": audio_summary,
        "reasons": reasons,
        "warnings": warnings,
        "elapsed_seconds": elapsed,
    }
