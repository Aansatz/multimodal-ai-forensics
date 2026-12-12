"""Audio Deepfake & Acoustic Forensics (`/analyze/audio` — 5th Tab).

Accepts `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`.
  - Decodes native sample rate for acoustic forensics (8-12 kHz neural vocoder roll-off,
    spectral flatness, zero-crossing rate variance, Mel-spectrogram base64 PNG) via
    `soundfile` / `librosa` with automatic `imageio_ffmpeg` fallback.
  - Resamples to 16 kHz mono for neural deepfake classification via
    `MelodyMachine/Deepfake-audio-detection-V2` (fallback: `mo-thecreator/Deepfake-audio-detection`).
  - For clips > 5s, scans overlapping 4s windows and aggregates peak + mean deepfake probability
    so short spliced AI voice segments are not diluted.
  - Enforces < 2.0s data-sufficiency guardrail (`low_confidence: True`).
"""
from __future__ import annotations

import base64
import io
import logging
import os
import subprocess
import tempfile
import time
from typing import Callable, List, Optional, Tuple

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from core import calibration, config
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import CancelledError, check_deadline, manager

log = logging.getLogger("analyzers.audio")

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac", ".webm"}


def _decode_with_ffmpeg(data: bytes, suffix: str, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, f"in{suffix or '.bin'}")
        out_path = os.path.join(tmp, "out.wav")
        with open(in_path, "wb") as f:
            f.write(data)
        cmd = [ffmpeg_exe, "-y", "-i", in_path, "-ac", "1"]
        if target_sr:
            cmd += ["-ar", str(target_sr)]
        cmd += ["-f", "wav", out_path]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90, check=False)
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise ValueError(f"ffmpeg decode failed: {proc.stderr.decode('utf-8', 'ignore')[-200:]}")
        y, sr = sf.read(out_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        return y.astype(np.float32), int(sr)


def load_audio_bytes(data: bytes, filename: str = "") -> Tuple[np.ndarray, int, bool]:
    """Return `(mono_waveform_native_sr, native_sr, used_ffmpeg_fallback)`."""
    ext = os.path.splitext(filename.lower())[1] or ".wav"
    # Fast direct decode via soundfile (.wav, .flac, .ogg, many .mp3 builds)
    try:
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if y.size > 0 and sr > 0:
            return y.astype(np.float32), int(sr), False
    except Exception:
        pass

    # Fallback via bundled imageio-ffmpeg binary (handles .m4a, .aac, VBR .mp3, .webm reliably)
    try:
        y, sr = _decode_with_ffmpeg(data, ext)
        if y.size > 0 and sr > 0:
            return y, sr, True
    except Exception as exc:
        raise ValueError(f"invalid_audio: {exc}") from exc
    raise ValueError("invalid_audio: empty stream")


def render_mel_spectrogram_png(y: np.ndarray, sr: int) -> str:
    """Render a clean dark-UI Mel-Spectrogram heatmap as a base64 PNG."""
    # Cap visualization buffer to 60s for crisp rendering & low RAM
    max_samples = min(len(y), sr * 60)
    y_vis = y[:max_samples]
    n_fft = min(2048, max(256, int(2 ** np.floor(np.log2(max(256, len(y_vis) // 8))))))
    hop = max(128, n_fft // 4)
    S = librosa.feature.melspectrogram(
        y=y_vis, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=96, fmax=min(sr / 2.0, 16000.0)
    )
    S_db = librosa.power_to_db(S, ref=np.max)

    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=130)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    duration_vis = len(y_vis) / float(sr)
    fmax_khz = min(sr / 2.0, 16000.0) / 1000.0
    im = ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0.0, max(0.01, duration_vis), 0.0, fmax_khz],
        vmin=-80.0,
        vmax=0.0,
    )
    ax.set_xlabel("Time (s)", color="#8b98a9", fontsize=8)
    ax.set_ylabel("Mel Freq (kHz)", color="#8b98a9", fontsize=8)
    ax.tick_params(colors="#8b98a9", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2b3440")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#8b98a9", labelcolor="#8b98a9", labelsize=7)
    cbar.outline.set_edgecolor("#2b3440")
    fig.tight_layout(pad=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def compute_acoustic_forensics(y_native: np.ndarray, sr_native: int) -> Tuple[float, dict, List[dict]]:
    """Compute High-Frequency Cutoff Ratio (8-12 kHz vocoder roll-off), Spectral Flatness, and ZCR variance."""
    # Cap analysis buffer to 120s for fast STFT
    y_seg = y_native[: min(len(y_native), sr_native * 120)]
    peak = float(np.max(np.abs(y_seg))) if y_seg.size else 0.0
    if peak > 1e-6:
        y_seg = y_seg / peak

    n_fft = 2048 if len(y_seg) >= 2048 else max(256, 2 ** int(np.floor(np.log2(max(256, len(y_seg))))))
    hop = max(128, n_fft // 4)
    stft_mag = np.abs(librosa.stft(y_seg, n_fft=n_fft, hop_length=hop))
    power = stft_mag ** 2
    freqs = librosa.fft_frequencies(sr=sr_native, n_fft=n_fft)
    nyquist = sr_native / 2.0

    total_power = float(power[(freqs >= 80.0)].sum()) or 1e-12
    # If native sample rate supports >= 10 kHz Nyquist, measure true >8 kHz vocoder cutoff;
    # otherwise measure upper-quarter Nyquist roll-off (> 5.5 kHz for 16 kHz audio).
    cutoff_hz = 8000.0 if nyquist >= 10000.0 else 0.68 * nyquist
    hf_mask = freqs >= cutoff_hz
    hf_cutoff_ratio = float(power[hf_mask].sum() / total_power) if hf_mask.any() else 0.0

    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]
    mean_flatness = float(np.mean(flatness)) if flatness.size else 0.0

    zcr = librosa.feature.zero_crossing_rate(y_seg, frame_length=n_fft, hop_length=hop)[0]
    zcr_mean = float(np.mean(zcr)) if zcr.size else 0.0
    zcr_var = float(np.var(zcr)) if zcr.size else 0.0

    rms = librosa.feature.rms(S=stft_mag)[0]
    silence_ratio = float(np.mean(rms < 0.008)) if rms.size else 0.0

    score = 45.0
    bullets: List[dict] = []

    if nyquist >= 10000.0 and hf_cutoff_ratio < 0.0015:
        score += 20.0
        bullets.append(L(
            f"Yüksek frekans kesilmesi ({cutoff_hz / 1000:.1f} kHz üzeri enerji %{hf_cutoff_ratio * 100:.3f}); "
            "16/24 kHz nöral vokoder dar bant izi olabilir.",
            f"Sharp high-frequency roll-off (energy above {cutoff_hz / 1000:.1f} kHz is {hf_cutoff_ratio * 100:.3f}%); "
            "characteristic of 16/24 kHz neural vocoders.",
        ))
    else:
        bullets.append(L(
            f"Yüksek frekans enerji oranı ({cutoff_hz / 1000:.1f} kHz üzeri): %{hf_cutoff_ratio * 100:.3f} "
            f"(örnekleme hızı {sr_native} Hz).",
            f"High-frequency energy ratio (above {cutoff_hz / 1000:.1f} kHz): {hf_cutoff_ratio * 100:.3f}% "
            f"(native sample rate {sr_native} Hz).",
        ))

    if zcr_var < 0.00045:
        score += 12.0
        bullets.append(L(
            f"Sıfır geçiş oranı (ZCR) varyansı düşük ({zcr_var:.6f}); TTS/sentetik seslerde görülen tekdüze artikülasyon sinyali.",
            f"Low zero-crossing rate (ZCR) variance ({zcr_var:.6f}); uniform articulation signal often seen in TTS/synthetic speech.",
        ))
    else:
        score -= 6.0
        bullets.append(L(
            f"Sıfır geçiş oranı (ZCR) ortalaması {zcr_mean:.4f}, varyansı {zcr_var:.6f}.",
            f"Zero-crossing rate (ZCR) mean {zcr_mean:.4f}, variance {zcr_var:.6f}.",
        ))

    if mean_flatness > 0.08:
        score += 8.0
    bullets.append(L(
        f"Ortalama spektral düzlük (spectral flatness): {mean_flatness:.4f}.",
        f"Mean spectral flatness: {mean_flatness:.4f}.",
    ))

    score = round(max(5.0, min(95.0, score)), 1)
    metrics = {
        "native_sample_rate": sr_native,
        "hf_cutoff_hz": round(cutoff_hz, 1),
        "hf_cutoff_ratio": round(hf_cutoff_ratio, 6),
        "hf_cutoff_percent": round(hf_cutoff_ratio * 100.0, 4),
        "spectral_flatness": round(mean_flatness, 5),
        "zcr_mean": round(zcr_mean, 5),
        "zcr_variance": round(zcr_var, 6),
        "silence_ratio": round(silence_ratio, 4),
    }
    return score, metrics, bullets


def _fake_index_from_id2label(id2label: dict) -> int:
    for idx_k, lbl in (id2label or {}).items():
        low = str(lbl).lower()
        if any(w in low for w in ("fake", "spoof", "deepfake", "synthetic", "ai")):
            return int(idx_k)
    return 0


@torch.inference_mode()
def _classify_audio_windows(
    y_16k: np.ndarray,
    mode: str,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> Tuple[Optional[float], List[dict], Optional[dict], bool, bool]:
    """Run Wav2Vec2 deepfake classification over 4-second windows (overlapping in clips > 5s)."""
    sr = config.AUDIO_SR
    duration = len(y_16k) / float(sr)
    win_samples = int(config.AUDIO_WINDOW_S * sr)
    hop_samples = int(config.AUDIO_HOP_S[mode] * sr)

    if duration <= 5.0 or len(y_16k) <= win_samples:
        spans = [(0, len(y_16k))]
    else:
        spans = [(s, s + win_samples) for s in range(0, len(y_16k) - win_samples + 1, hop_samples)]
        if spans[-1][1] < len(y_16k):
            spans.append((len(y_16k) - win_samples, len(y_16k)))

    sampled = False
    max_win = config.AUDIO_MAX_WINDOWS[mode]
    if len(spans) > max_win:
        idx = np.unique(np.round(np.linspace(0, len(spans) - 1, max_win)).astype(int))
        spans = [spans[int(i)] for i in idx]
        sampled = True

    used_fallback_model = False
    res = None
    with manager.inference_lock:
        try:
            if progress:
                progress(0, len(spans), "loading_models")
            for rank, repo in enumerate(config.AUDIO_CLASSIFIERS):
                try:
                    res = manager.get_audio_classifier(repo)
                    used_fallback_model = rank > 0
                    break
                except Exception as exc:
                    log.warning("Audio model %s failed: %r", repo, exc)
            if res is None:
                return None, [], None, False, sampled

            fake_idx = _fake_index_from_id2label(getattr(res.model.config, "id2label", {}))
            param_dtype = next(res.model.parameters()).dtype
            segments: List[dict] = []

            deadline = time.time() + config.ANALYSIS_TIMEOUT_SECONDS
            for i, (s, e) in enumerate(spans):
                check_deadline(deadline, cancelled)
                log.info("[Audio Deepfake] Window %d/%d (%.1f-%.1fs)...", i + 1, len(spans), s / sr, e / sr)
                if progress:
                    progress(i, len(spans), "classifying")
                chunk = y_16k[s:e]
                # Peak-normalize each window gently for consistent Wav2Vec2 input levels
                pk = float(np.max(np.abs(chunk))) if chunk.size else 0.0
                if pk > 1e-5:
                    chunk = chunk / pk
                inputs = res.processor(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
                inputs = {
                    k: v.to(device=res.device, dtype=param_dtype)
                    if v.is_floating_point()
                    else v.to(device=res.device)
                    for k, v in inputs.items()
                }
                logits = res.model(**inputs).logits[0].float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                p_fake = float(probs[fake_idx]) * 100.0
                segments.append({
                    "index": i + 1,
                    "start_sec": round(s / sr, 2),
                    "end_sec": round(e / sr, 2),
                    "deepfake_probability": round(p_fake, 1),
                })

            if progress:
                progress(len(spans), len(spans), "finalizing")

            probs_arr = np.array([seg["deepfake_probability"] for seg in segments], dtype=np.float64)
            peak_p = float(probs_arr.max())
            mean_p = float(probs_arr.mean())
            # Aggregate peak + mean so short spliced AI segments in longer clips aren't diluted
            agg_p = mean_p if len(segments) == 1 else (0.55 * peak_p + 0.45 * mean_p)
            model_info = {
                "repo_id": res.repo_id,
                "device": res.device,
                "dtype": res.dtype,
                "peak_probability": round(peak_p, 1),
                "mean_probability": round(mean_p, 1),
                "windows_analyzed": len(segments),
            }
            return round(agg_p, 1), segments, model_info, used_fallback_model, sampled
        finally:
            manager.release_all()


def analyze_audio(
    data: bytes,
    filename: str = "",
    mode: str = config.DEFAULT_MODE,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    t0 = time.time()

    y_native, sr_native, used_ffmpeg = load_audio_bytes(data, filename=filename)
    duration = len(y_native) / float(sr_native)
    if duration > config.MAX_AUDIO_SECONDS:
        raise ValueError("too_large")

    if progress:
        progress(0, 2, "acoustic")
    mel_b64 = render_mel_spectrogram_png(y_native, sr_native)
    acoustic_score, acoustic_metrics, acoustic_bullets = compute_acoustic_forensics(y_native, sr_native)

    warnings: List[dict] = []
    if used_ffmpeg:
        warnings.append(warning_payload("audio_decoder_fallback"))

    # Data Sufficiency Guardrail (< 2.0 seconds)
    if duration < config.MIN_AUDIO_SECONDS:
        warnings.insert(0, warning_payload("low_confidence_audio"))
        return {
            "filename": filename,
            "mode": mode,
            "mode_label": MODE_NAMES[mode],
            "badge": BADGES[mode],
            "low_confidence": True,
            "duration_seconds": round(duration, 2),
            "ai_probability": None,
            "neural_score": None,
            "heuristic_score": acoustic_score,
            "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
            "verdict": calibration.standardized_verdict(None, low_confidence=True, audio=True),
            "mel_spectrogram_png_base64": mel_b64,
            "acoustic": acoustic_metrics,
            "segments": [],
            "reasons": [
                L(
                    f"Ses süresi {duration:.2f} sn (minimum {config.MIN_AUDIO_SECONDS:.0f} sn gerekli).",
                    f"Audio duration is {duration:.2f}s (minimum {config.MIN_AUDIO_SECONDS:.0f}s required).",
                ),
                *acoustic_bullets,
            ],
            "warnings": warnings,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

    # Resample to 16 kHz mono for Wav2Vec2 neural deepfake classifier
    if sr_native != config.AUDIO_SR:
        y_16k = librosa.resample(y_native, orig_sr=sr_native, target_sr=config.AUDIO_SR).astype(np.float32)
    else:
        y_16k = y_native

    neural_pct, segments, model_info, used_fb_model, sampled = _classify_audio_windows(
        y_16k, mode=mode, progress=progress, cancelled=cancelled
    )
    if used_fb_model:
        warnings.append(warning_payload("audio_classifier_fallback"))
    if sampled:
        warnings.append(warning_payload("sampled"))

    reasons: List[dict] = []
    if neural_pct is not None and model_info is not None:
        fused_pct = calibration.fuse_scores(neural_pct, acoustic_score)
        reasons.append(L(
            f"Nöral ses deepfake modeli ({model_info['repo_id'].split('/')[-1]}): "
            f"tepe %{model_info['peak_probability']} / ortalama %{model_info['mean_probability']} "
            f"({model_info['windows_analyzed']} pencere) → %{neural_pct} nöral skor.",
            f"Neural audio deepfake model ({model_info['repo_id'].split('/')[-1]}): "
            f"peak {model_info['peak_probability']}% / mean {model_info['mean_probability']}% "
            f"({model_info['windows_analyzed']} windows) → {neural_pct}% neural score.",
        ))
        reasons.append(L(
            f"Kalibre füzyon: %85 Nöral (%{neural_pct}) + %15 Akustik Adli Analiz (%{acoustic_score}) = %{fused_pct}.",
            f"Calibrated fusion: 85% Neural ({neural_pct}%) + 15% Acoustic Forensics ({acoustic_score}%) = {fused_pct}%.",
        ))
    else:
        warnings.append(warning_payload("classifier_unavailable"))
        fused_pct = acoustic_score

    reasons.extend(acoustic_bullets)
    warnings.append(warning_payload("heuristic_only"))
    verdict = calibration.standardized_verdict(fused_pct, low_confidence=False, audio=True)

    return {
        "filename": filename,
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "low_confidence": False,
        "duration_seconds": round(duration, 2),
        "ai_probability": fused_pct,
        "ai_signal_score": fused_pct,
        "neural_score": neural_pct,
        "heuristic_score": acoustic_score,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "model": model_info,
        "verdict": verdict,
        "mel_spectrogram_png_base64": mel_b64,
        "acoustic": acoustic_metrics,
        "segments": segments,
        "reasons": reasons,
        "warnings": warnings,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
