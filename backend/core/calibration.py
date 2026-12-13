"""Standardized calibration curves, 85/15 neural-first fusion, verdict bands, and data-sufficiency guardrails."""
from __future__ import annotations

import math
from typing import Dict, Optional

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


def calibrate_dual_lm_signals(
    domain_key: str,
    binoculars_ratio: float,
    curvature_d: float,
    mean_log_rank: float,
    top5_hit_rate: float,
    po_nll_ratio: Optional[float] = None,
) -> dict:
    """Convert dual-LM telemetry into calibrated sub-probabilities and combined neural %."""
    cal = DOMAIN_CALIBRATION.get(domain_key, DOMAIN_CALIBRATION["text_en_05b"])
    p_bino = linear_prob(binoculars_ratio, cal["bino_mid"], cal["bino_scale"], higher_is_ai=False)
    p_curv = linear_prob(curvature_d, cal["curv_mid"], cal["curv_scale"], higher_is_ai=True)
    p_rank = linear_prob(mean_log_rank, cal["rank_mid"], cal["rank_scale"], higher_is_ai=False)
    p_top5 = linear_prob(top5_hit_rate, cal["top5_mid"], cal["top5_scale"], higher_is_ai=True)

    components = {
        "binoculars_ai_pct": round(p_bino, 1),
        "curvature_ai_pct": round(p_curv, 1),
        "log_rank_ai_pct": round(p_rank, 1),
        "top5_ai_pct": round(p_top5, 1),
    }

    if po_nll_ratio is not None and "po_mid" in cal:
        p_po = linear_prob(po_nll_ratio, cal["po_mid"], cal["po_scale"], higher_is_ai=False)
        components["rlhf_alignment_ai_pct"] = round(p_po, 1)
        structural_rlhf = 0.34 * p_bino + 0.33 * p_curv + 0.33 * p_po
        lexical_pred = 0.65 * p_rank + 0.35 * p_top5
        neural_pct = 0.72 * structural_rlhf + 0.28 * lexical_pred
        # Prevent domain-specific technical vocabulary (e.g., Claude/Gemini whitepapers) from masking strong RLHF structure
        if structural_rlhf >= 68.0:
            neural_pct = max(neural_pct, 0.88 * structural_rlhf + 0.12 * lexical_pred)
        # Conversely catch classic generic GPT essays with high lexical predictability
        elif p_rank >= 75.0 and p_curv >= 24.0:
            neural_pct = max(neural_pct, 0.44 * structural_rlhf + 0.56 * lexical_pred)
    else:
        wb, wc, wr, wt = cal["weights"]
        neural_pct = wb * p_bino + wc * p_curv + wr * p_rank + wt * p_top5

    neural_pct = max(0.0, min(100.0, neural_pct))
    return {
        "neural_score": round(neural_pct, 1),
        "components": components,
        "calibration_profile": domain_key,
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
