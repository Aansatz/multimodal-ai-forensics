"""Standardized calibration curves, 85/15 neural-first fusion, verdict bands, and forensic guardrails."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

from core import config
from core.i18n import AUDIO_VERDICTS, VERDICTS, verdict_payload


def sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def linear_prob(value: float, midpoint: float, scale: float, higher_is_ai: bool = True) -> float:
    """Smooth logistic mapping to [0, 100]% centered at `midpoint`."""
    z = (value - midpoint) / max(1e-6, scale)
    if not higher_is_ai:
        z = -z
    return 100.0 * sigmoid(z)


# Domain-calibrated midpoints & scales for the 3 dual-LM mathematical signals:
#   1) binoculars = log_ppl(observer) / log_xppl(observer, performer)  -> LOWER means more AI-like
#   2) curvature_d = sum(log_p - mu) / sqrt(sum(var))                  -> HIGHER means more AI-like
#   3) mean_log_rank = mean(log(rank >= 1))                            -> LOWER means more AI-like
#   4) top5_hit_rate = fraction of tokens in performer's top-5         -> HIGHER means more AI-like
DOMAIN_CALIBRATION: Dict[str, dict] = {
    "code_15b": {
        "bino_mid": 0.875,
        "bino_scale": 0.065,
        "curv_mid": 0.65,
        "curv_scale": 0.75,
        "rank_mid": 0.62,
        "rank_scale": 0.22,
        "top5_mid": 0.86,
        "top5_scale": 0.055,
        "weights": (0.34, 0.28, 0.20, 0.18),
    },
    "code_05b": {
        "bino_mid": 0.885,
        "bino_scale": 0.065,
        "curv_mid": 0.55,
        "curv_scale": 0.75,
        "rank_mid": 0.66,
        "rank_scale": 0.23,
        "top5_mid": 0.84,
        "top5_scale": 0.060,
        "weights": (0.34, 0.28, 0.20, 0.18),
    },
    "text_15b": {
        "bino_mid": 1.135,
        "bino_scale": 0.040,
        "curv_mid": -2.40,
        "curv_scale": 0.60,
        "po_mid": 1.016,
        "po_scale": 0.012,
        "rank_mid": 2.34,
        "rank_scale": 0.20,
        "top5_mid": 0.515,
        "top5_scale": 0.042,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
    "text_05b": {
        "bino_mid": 1.155,
        "bino_scale": 0.038,
        "curv_mid": -2.65,
        "curv_scale": 0.55,
        "po_mid": 1.018,
        "po_scale": 0.011,
        "rank_mid": 2.38,
        "rank_scale": 0.18,
        "top5_mid": 0.505,
        "top5_scale": 0.038,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
    "text_en_05b": {
        "bino_mid": 1.155,
        "bino_scale": 0.038,
        "curv_mid": -2.65,
        "curv_scale": 0.55,
        "po_mid": 1.018,
        "po_scale": 0.011,
        "rank_mid": 2.38,
        "rank_scale": 0.18,
        "top5_mid": 0.505,
        "top5_scale": 0.038,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
    "text_tr_05b": {
        "bino_mid": 0.996,
        "bino_scale": 0.032,
        "curv_mid": 0.38,
        "curv_scale": 0.72,
        "po_mid": 0.960,
        "po_scale": 0.015,
        "rank_mid": 2.14,
        "rank_scale": 0.21,
        "top5_mid": 0.575,
        "top5_scale": 0.045,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
    "text_en_15b": {
        "bino_mid": 1.135,
        "bino_scale": 0.040,
        "curv_mid": -2.40,
        "curv_scale": 0.60,
        "po_mid": 1.016,
        "po_scale": 0.012,
        "rank_mid": 2.34,
        "rank_scale": 0.20,
        "top5_mid": 0.515,
        "top5_scale": 0.042,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
    "text_tr_15b": {
        "bino_mid": 1.020,
        "bino_scale": 0.035,
        "curv_mid": -0.15,
        "curv_scale": 0.75,
        "po_mid": 0.978,
        "po_scale": 0.016,
        "rank_mid": 2.30,
        "rank_scale": 0.22,
        "top5_mid": 0.545,
        "top5_scale": 0.048,
        "weights": (0.28, 0.28, 0.24, 0.20),
    },
}


# Regex patterns for detecting OCR-corrupted tokens (scanned/typewritten archives)
_OCR_MID_PUNCT_RE = re.compile(r"[A-Za-z][;:~«»°•!><|][A-Za-z]|[A-Za-z]\.[A-Za-z]{2,}\.[A-Za-z]")
_OCR_DIGIT_IN_WORD_RE = re.compile(r"[a-z]{2,}[0-9][a-z]{2,}|[A-Za-z][0-9][a-z]{2,}[0-9]?")
_OCR_WEIRD_CASE_RE = re.compile(r"^[a-z]{2,}[A-Z]{2,}[a-z]*$|^[a-z]+[A-Z][a-z]+[A-Z][a-z]*$")
_OCR_SYMBOL_RUN_RE = re.compile(r"[~«»°•¬¦]{1,}|[.,;:'\"\-_]{4,}")
_KNOWN_MIXED_WHITELIST = {
    "arXiv", "LaTeX", "BibTeX", "Overleaf", "PyMuPDF", "FastAPI", "JavaScript",
    "TypeScript", "ChatGPT", "DeepSeek", "OpenAI", "YouTube", "GitHub", "MacOS",
    "iOS", "eMail", "AdS", "dS", "pH", "mRNA", "tRNA", "kHz", "MHz", "GHz",
}


def estimate_ocr_noise(text: str) -> dict:
    """Lightweight detector for scanned / heavy OCR-corrupted archive text."""
    if not text or not text.strip():
        return {"ocr_noise_ratio": 0.0, "is_heavy_ocr": False, "malformed_count": 0, "total_tokens": 0}

    tokens = re.findall(r"\S+", text)
    total = len(tokens)
    if total == 0:
        return {"ocr_noise_ratio": 0.0, "is_heavy_ocr": False, "malformed_count": 0, "total_tokens": 0}

    malformed = 0
    for raw_tok in tokens:
        tok = raw_tok.strip("()[]{}.,:;\"'!?")
        if len(tok) < 3:
            continue
        if tok.startswith(("http://", "https://", "www.", "arXiv:", "arxiv:", "\\")):
            continue
        if tok in _KNOWN_MIXED_WHITELIST:
            continue

        # Classic OCR garble: mid-word weird punctuation, digits replacing letters (0/o, 1/l, 9/g),
        # erratic case switching (ctfeOU, ohltTiai), or stray scanner symbols.
        if _OCR_MID_PUNCT_RE.search(tok):
            malformed += 1
        elif _OCR_DIGIT_IN_WORD_RE.search(tok) and not re.match(r"^[a-zA-Z]{1,3}\d+$", tok):
            malformed += 1
        elif _OCR_WEIRD_CASE_RE.match(tok):
            malformed += 1
        elif _OCR_SYMBOL_RUN_RE.search(raw_tok):
            malformed += 1

    ratio = malformed / max(1, total)
    is_heavy = total >= 25 and ratio >= 0.055
    return {
        "ocr_noise_ratio": round(ratio, 4),
        "is_heavy_ocr": is_heavy,
        "malformed_count": malformed,
        "total_tokens": total,
    }


def calibrate_dual_lm_signals(
    domain_key: str,
    binoculars_ratio: float,
    curvature_d: float,
    mean_log_rank: float,
    top5_hit_rate: float,
    po_nll_ratio: Optional[float] = None,
    log_ppl: Optional[float] = None,
    ocr_noise_ratio: float = 0.0,
) -> dict:
    """Convert dual-LM telemetry into calibrated sub-probabilities and combined neural %."""
    cal = DOMAIN_CALIBRATION.get(domain_key, DOMAIN_CALIBRATION["text_en_05b"])
    p_bino_raw = linear_prob(binoculars_ratio, cal["bino_mid"], cal["bino_scale"], higher_is_ai=False)
    p_curv_raw = linear_prob(curvature_d, cal["curv_mid"], cal["curv_scale"], higher_is_ai=True)
    p_rank = linear_prob(mean_log_rank, cal["rank_mid"], cal["rank_scale"], higher_is_ai=False)
    p_top5 = linear_prob(top5_hit_rate, cal["top5_mid"], cal["top5_scale"], higher_is_ai=True)

    # Guardrail 1: Out-of-Distribution (high log-PPL / high log-rank / heavy OCR noise) dampening.
    # In heavily scanned/corrupted archives (e.g. 1950s typewritten OCR), log-PPL explodes (>4.5)
    # and Binoculars ratios can map spuriously to 85%+ AI even though the text is unreadable to an LLM.
    ood_severity = 0.0
    if domain_key.startswith("text"):
        sev_ppl = max(0.0, (float(log_ppl) - 4.5) / 1.5) if log_ppl is not None else 0.0
        sev_rank = max(0.0, (float(mean_log_rank) - 2.85) / 0.70)
        sev_ocr = max(0.0, (float(ocr_noise_ratio) - 0.05) / 0.10)
        ood_severity = min(1.0, max(sev_ppl, sev_rank, sev_ocr))

    p_bino = p_bino_raw
    p_curv = p_curv_raw
    if ood_severity > 0.0:
        bino_damp = 0.72 * ood_severity
        curv_damp = 0.55 * ood_severity
        p_bino = p_bino_raw * (1.0 - bino_damp) + 15.0 * bino_damp
        p_curv = p_curv_raw * (1.0 - curv_damp) + 20.0 * curv_damp

    components = {
        "binoculars_ai_pct": round(p_bino, 1),
        "curvature_ai_pct": round(p_curv, 1),
        "log_rank_ai_pct": round(p_rank, 1),
        "top5_ai_pct": round(p_top5, 1),
    }
    if ood_severity > 0.0:
        components["ood_dampening_factor"] = round(ood_severity, 3)

    if po_nll_ratio is not None and "po_mid" in cal:
        p_po = linear_prob(po_nll_ratio, cal["po_mid"], cal["po_scale"], higher_is_ai=False)
        components["rlhf_alignment_ai_pct"] = round(p_po, 1)
        structural_rlhf = 0.34 * p_bino + 0.33 * p_curv + 0.33 * p_po
        lexical_pred = 0.65 * p_rank + 0.35 * p_top5
        neural_pct = 0.72 * structural_rlhf + 0.28 * lexical_pred

        # Prevent domain-specific technical vocabulary (e.g., Claude/Gemini whitepapers)
        # from masking strong RLHF structure.
        if structural_rlhf >= 68.0 and ood_severity < 0.25:
            neural_pct = max(neural_pct, 0.88 * structural_rlhf + 0.12 * lexical_pred)
        # Conversely catch classic generic GPT essays with high lexical predictability,
        # ONLY when RLHF alignment is not strongly opposing AI (protects formulaic/math prose).
        elif p_rank >= 75.0 and p_curv >= 24.0 and p_po >= 25.0 and ood_severity < 0.20:
            neural_pct = max(neural_pct, 0.44 * structural_rlhf + 0.56 * lexical_pred)

        # Gentle protection for technical/academic prose where RLHF alignment is near-zero (<= 12%),
        # preventing repetitive equations/terminology from pinning the entire score above 80%.
        if domain_key.startswith("text") and p_po <= 12.0 and neural_pct > 62.0:
            pull = 0.32 * (1.0 - p_po / 12.0)
            neural_pct = neural_pct * (1.0 - pull) + max(48.0, structural_rlhf * 0.88) * pull
    else:
        wb, wc, wr, wt = cal["weights"]
        neural_pct = wb * p_bino + wc * p_curv + wr * p_rank + wt * p_top5

    neural_pct = max(0.0, min(100.0, neural_pct))
    return {
        "neural_score": round(neural_pct, 1),
        "components": components,
        "calibration_profile": domain_key,
        "ood_guardrail_active": ood_severity >= 0.25,
    }


def apply_document_guardrails(
    fused_pct: float,
    neural_pct: float,
    heuristic_pct: float,
    rlhf_ai_pct: Optional[float] = None,
    burstiness_cv: Optional[float] = None,
    human_clue_count: int = 0,
    ai_clue_count: int = 0,
    localized_ai_polish: bool = False,
    ocr_info: Optional[dict] = None,
    log_ppl: Optional[float] = None,
    section_scores: Optional[List[float]] = None,
) -> dict:
    """Apply post-fusion forensic guardrails for OCR archives, academic polishing, and verdict clarity."""
    adjusted_pct = float(fused_pct)
    alerts_tr: List[str] = []
    alerts_en: List[str] = []
    notes_tr: List[str] = []
    notes_en: List[str] = []

    is_heavy_ocr = bool(ocr_info and ocr_info.get("is_heavy_ocr"))
    high_ppl = log_ppl is not None and float(log_ppl) > 4.5

    # 1. OCR Noise / High log-PPL Alert
    if is_heavy_ocr or high_ppl:
        alerts_tr.append(
            "Taranmış / yoğun OCR gürültülü belge tespit edildi; dil modeli sinyali kalibrasyon kalkanıyla dengelendi."
        )
        alerts_en.append(
            "Scanned / heavy OCR noise detected; LLM signal dampened by calibration guardrail."
        )
        # Ensure heavily corrupted archive text with low stylometry isn't dragged into AI band
        if heuristic_pct <= 35.0 and adjusted_pct > 34.0:
            adjusted_pct = min(adjusted_pct, 0.55 * adjusted_pct + 0.45 * heuristic_pct)

    # 2. Academic Human Counter-Evidence & Localized AI-Polishing Calibration
    strong_human_rhythm = burstiness_cv is not None and float(burstiness_cv) >= 0.65
    very_low_rlhf = rlhf_ai_pct is not None and float(rlhf_ai_pct) <= 15.0
    if (
        not is_heavy_ocr
        and adjusted_pct >= config.BAND_HYBRID_MAX
        and very_low_rlhf
        and strong_human_rhythm
        and human_clue_count >= 3
        and (localized_ai_polish or ai_clue_count <= human_clue_count + 2)
    ):
        # Pull extreme academic false-positive down into the Hybrid / AI Language Polishing band (~48-58%)
        target = 52.0 + min(6.0, max(0.0, (adjusted_pct - 60.0) * 0.18))
        adjusted_pct = round(min(adjusted_pct, target), 1)
        notes_tr.append(
            f"Akademik kalibrasyon kalkanı: Çok düşük RLHF hizalanması (%{rlhf_ai_pct:.1f}), yüksek cümle ritmi "
            f"(CV={burstiness_cv:.2f}) ve {human_clue_count} adet organik insan yazımı karşı-kanıtı nedeniyle karar "
            f"Hibrit / AI Dil Düzeltmesi bandına dengelendi (%{adjusted_pct:.1f})."
        )
        notes_en.append(
            f"Academic calibration guardrail: Very low RLHF alignment ({rlhf_ai_pct:.1f}%), high sentence burstiness "
            f"(CV={burstiness_cv:.2f}), and {human_clue_count} organic human counter-evidence clues balanced the verdict "
            f"into the Hybrid / AI Language Polishing band ({adjusted_pct:.1f}%)."
        )

    # 3. Section vs. Overall Verdict Clarity Note
    if section_scores and len(section_scores) >= 2:
        all_hybrid = all(config.BAND_HUMAN_MAX <= s < config.BAND_HYBRID_MAX for s in section_scores)
        if all_hybrid and adjusted_pct < config.BAND_HUMAN_MAX:
            notes_tr.append(
                f"Not: Tüm ara bölümler belirsiz/hibrit sınırında (%{min(section_scores):.1f}–%{max(section_scores):.1f}) "
                f"görünse de güçlü insan stilometrisi (%{heuristic_pct:.1f}) nihai füzyon skorunu İnsan Üretimi bandına (%{adjusted_pct:.1f}) çekmiştir."
            )
            notes_en.append(
                f"Note: Although individual sections sit in the Uncertain/Hybrid range ({min(section_scores):.1f}%–{max(section_scores):.1f}%), "
                f"strong human stylometry ({heuristic_pct:.1f}%) shifted the final calibrated score into the Likely Human band ({adjusted_pct:.1f}%)."
            )

    adjusted_pct = round(max(0.0, min(100.0, adjusted_pct)), 1)
    return {
        "ai_probability": adjusted_pct,
        "alerts_tr": alerts_tr,
        "alerts_en": alerts_en,
        "notes_tr": notes_tr,
        "notes_en": notes_en,
    }


def token_ai_likelihoods(
    domain_key: str,
    obs_nll,
    xppl,
    perf_logp_true,
    perf_mu,
    perf_var,
):
    """Per-token [0.0, 1.0] AI likelihood array for line-by-line or section heatmaps."""
    import numpy as np

    cal = DOMAIN_CALIBRATION.get(domain_key, DOMAIN_CALIBRATION["text_en_05b"])
    eps = 1e-6
    tok_bino = obs_nll / np.maximum(xppl, eps)
    tok_z = (perf_logp_true - perf_mu) / np.sqrt(np.maximum(perf_var, 1e-4))
    tok_curv_center = cal["curv_mid"] / 10.0 if domain_key.startswith("text") else 0.30

    # Smooth per-token logistic combination (token-level variance is wider than sequence-level)
    z_bino = -(tok_bino - cal["bino_mid"]) / (cal["bino_scale"] * 3.2)
    z_curv = (tok_z - tok_curv_center) / 0.75
    z = np.clip(0.50 * z_bino + 0.50 * z_curv, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fuse_scores(
    neural_pct: float,
    heuristic_pct: float,
    neural_weight: float = config.NEURAL_WEIGHT,
    heuristic_weight: float = config.HEURISTIC_WEIGHT,
) -> float:
    """85% Neural + 15% Heuristics/Forensics standardized fusion."""
    total_w = neural_weight + heuristic_weight
    if total_w <= 0:
        return round(float(neural_pct), 1)
    fused = (neural_weight * float(neural_pct) + heuristic_weight * float(heuristic_pct)) / total_w
    return round(max(0.0, min(100.0, fused)), 1)


def band_key(ai_pct: Optional[float], low_confidence: bool = False) -> str:
    """Standardized Calibrated Verdict Bands:
      0 - 35%  -> likely_human
      35 - 60% -> hybrid
      60 - 100% -> likely_ai
    """
    if low_confidence or ai_pct is None:
        return "insufficient"
    if ai_pct < config.BAND_HUMAN_MAX:
        return "likely_human"
    if ai_pct < config.BAND_HYBRID_MAX:
        return "hybrid"
    return "likely_ai"


def standardized_verdict(ai_pct: Optional[float], low_confidence: bool = False, audio: bool = False) -> dict:
    table = AUDIO_VERDICTS if audio else VERDICTS
    key = band_key(ai_pct, low_confidence=low_confidence)
    return verdict_payload(key, table=table)