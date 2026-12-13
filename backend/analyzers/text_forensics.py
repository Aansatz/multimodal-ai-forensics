"""Hybrid Text Forensics Engine (`/analyze/text`) — High Accuracy for Turkish & English.

Modes:
  - Fast Mode:
      * English text: Pretrained RoBERTa AI-text classifier (`fakespot-ai/roberta-base-ai-text-detection-v1`)
        across 150-200 word sections (85% weight) + Statistical Stylometry (15% weight).
      * Turkish / multilingual text: Sampled Dual-LM Qwen2.5-1.5B Binoculars + Fast-DetectGPT
        (3 windows max) so Turkish never suffers from English-only RoBERTa false classifications.
  - Max Accuracy Mode:
      * Full Sliding-Window Binoculars + Fast-DetectGPT Conditional Probability Curvature +
        Top-5 Hit Rate / Mean Log-Rank using `Qwen/Qwen2.5-1.5B` + `Qwen/Qwen2.5-1.5B-Instruct`
        (strong native Turkish & English representation) across the entire document.
      * Produces overlapping 150-200 word / paragraph visual heatmap sections (`sections` & `chunks`).

Enforces < 60-word data-sufficiency guardrail (`low_confidence: True`).
"""
from __future__ import annotations

import bisect
import math
import re
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

import logging

from core import calibration, config, forensic_evidence, latex_cleaner, text_cleaner
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import CancelledError, check_deadline, manager, run_dual_lm_forensics

log = logging.getLogger("analyzers.text")

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n{2,}")
_TR_CHARS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_STOPWORDS = {
    "bir", "ve", "bu", "için", "icin", "olarak", "ile", "daha", "gibi", "veya", "ancak",
    "tarafından", "önemli", "olan", "günümüzde", "sonuç", "bağlamda", "üzerinde", "kadar",
    "ama", "çok", "cok", "değil", "degil", "var", "yok", "ise", "hem", "böylece",
}

_AI_TRANSITIONS_EN = [
    "furthermore", "moreover", "in conclusion", "additionally", "consequently",
    "it is important to note", "plays a crucial role", "in today's digital",
    "delve into", "testament to", "not only", "on the other hand", "in summary",
    "by leveraging", "transformative", "landscape", "by contrast", "specifically,",
    "rather than", "alongside", "ensuring complete", "data sovereignty", "ultimately,",
]
_AI_TRANSITIONS_TR = [
    "bununla birlikte", "sonuç olarak", "öte yandan", "bu bağlamda", "günümüzde",
    "önemli bir rol", "özetle", "ayrıca", "dolayısıyla", "böylece", "dikkat çekmektedir",
    "kritik bir öneme", "vazgeçilmez bir", "büyük önem taşımaktadır", "ele alındığında",
    "göz önünde bulundurulduğunda", "sürdürülebilir", "kapsamlı bir şekilde",
    "aksine,", "şeffaf biçimde", "kritik avantajlar",
]


def detect_text_language(text: str) -> str:
    """Return `'tr'` for Turkish, `'en'` for English/Latin default."""
    sample = text[:25000]
    letters = sum(1 for c in sample if c.isalpha())
    if letters >= 30 and len(_TR_CHARS_RE.findall(sample)) / letters >= 0.010:
        return "tr"
    words = [w.lower() for w in _WORD_RE.findall(sample[:10000])]
    if words:
        tr_hits = sum(1 for w in words if w in _TR_STOPWORDS)
        if tr_hits / len(words) >= 0.045:
            return "tr"
    return "en"


def compute_text_stylometry(text: str, text_lang: str) -> Tuple[float, dict, List[dict]]:
    """Compute Sentence-Length Burstiness, Moving-Average Type-Token Ratio, and transition density."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    n_words = len(words)
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    sent_lens = [len(_WORD_RE.findall(s)) for s in raw_sents]
    sent_lens = [k for k in sent_lens if k >= 3]

    if len(sent_lens) >= 2:
        mean_sl = float(np.mean(sent_lens))
        std_sl = float(np.std(sent_lens))
        burstiness_cv = std_sl / max(1.0, mean_sl)
    else:
        mean_sl = float(n_words)
        burstiness_cv = 0.35

    # Moving-average Type-Token Ratio (window = 100 words) so long texts aren't penalized by length
    if n_words >= 100:
        win = 100
        step = max(25, (n_words - win) // 20 or 25)
        ttrs = [len(set(words[i : i + win])) / float(win) for i in range(0, n_words - win + 1, step)]
        mattr = float(np.mean(ttrs))
    elif n_words > 0:
        mattr = len(set(words)) / float(n_words)
    else:
        mattr = 0.0

    low_text = text.lower()
    markers = _AI_TRANSITIONS_TR if text_lang == "tr" else _AI_TRANSITIONS_EN
    transition_hits = sum(low_text.count(m) for m in markers)
    transitions_per_100w = (transition_hits / max(1, n_words)) * 100.0

    # Informal human punctuation / colloquial markers (!, ?, ..., conversational contractions/particles)
    exclam_q = text.count("!") + text.count("?") + text.count("...")

    score = 50.0
    bullets: List[dict] = []

    # 1) Continuous Burstiness signal (centered at CV=0.40; low CV -> uniform AI cadence, high CV -> human burstiness)
    if len(sent_lens) >= 2:
        burst_delta = max(-22.0, min(22.0, (0.40 - burstiness_cv) * 75.0))
        score += burst_delta
        if burstiness_cv < 0.28:
            bullets.append(L(
                f"Cümle uzunluğu patlamalılığı (burstiness CV={burstiness_cv:.2f}) düşük; "
                f"cümleler tekdüze uzunlukta (ort. {mean_sl:.1f} kelime, AI benzeri).",
                f"Low sentence-length burstiness (CV={burstiness_cv:.2f}); "
                f"uniform sentence cadence (avg {mean_sl:.1f} words, AI-like).",
            ))
        elif burstiness_cv > 0.50:
            bullets.append(L(
                f"Cümle uzunluğu çeşitliliği yüksek (burstiness CV={burstiness_cv:.2f}); doğal insan ritmi sinyali.",
                f"High sentence-length burstiness (CV={burstiness_cv:.2f}); natural human cadence signal.",
            ))
        else:
            bullets.append(L(
                f"Cümle uzunluğu çeşitliliği orta düzeyde (burstiness CV={burstiness_cv:.2f}, ort. {mean_sl:.1f} kelime).",
                f"Moderate sentence-length burstiness (CV={burstiness_cv:.2f}, avg {mean_sl:.1f} words).",
            ))

    # 2) Continuous Transition / discourse-marker density
    if transitions_per_100w > 0:
        score += min(20.0, 7.5 * transitions_per_100w)
    elif n_words >= 80:
        score -= 6.0
    if transitions_per_100w >= 1.2:
        bullets.append(L(
            f"Kalıplaşmış bağlaç/geçiş ifadesi yoğunluğu yüksek ({transition_hits} adet, 100 kelimede {transitions_per_100w:.1f}).",
            f"High density of formulaic discourse transitions ({transition_hits} hits, {transitions_per_100w:.1f} per 100 words).",
        ))

    # 3) Continuous MATTR lexical richness & informal punctuation
    if n_words >= 25:
        score += max(-10.0, min(10.0, (0.72 - mattr) * 55.0))
    bullets.append(L(
        f"Kelime çeşitliliği (MATTR): {mattr:.3f} ({n_words} kelime).",
        f"Lexical diversity (MATTR): {mattr:.3f} ({n_words} words).",
    ))
    if exclam_q >= 3 and transitions_per_100w < 0.5:
        score -= 8.0

    score = round(max(5.0, min(95.0, score)), 1)
    metrics = {
        "word_count": n_words,
        "sentence_count": len(sent_lens),
        "avg_sentence_words": round(mean_sl, 2),
        "burstiness_cv": round(burstiness_cv, 3),
        "type_token_ratio": round(mattr, 4),
        "transition_hits": transition_hits,
        "transitions_per_100w": round(transitions_per_100w, 3),
    }
    return score, metrics, bullets


def build_word_sections(
    text: str,
    window_words: int = 180,
    stride_words: int = 120,
) -> List[Tuple[int, int, str]]:
    """Split text into 150-200 word overlapping (or paragraph-aligned) windows with exact char offsets."""
    # If text has natural paragraphs of reasonable length and total words <= 260, keep single or natural paragraphs
    word_matches = list(_WORD_RE.finditer(text))
    n = len(word_matches)
    if n == 0:
        return []
    if n <= window_words:
        return [(0, len(text), text)]

    sections: List[Tuple[int, int, str]] = []
    # Scale window size up gently on very long documents (e.g. 30-page PDFs) so UI heatmap stays crisp (<=24 sections)
    eff_stride = max(40, stride_words, int(math.ceil(n / config.MAX_TEXT_HEATMAP_SECTIONS)))
    eff_win = max(window_words, eff_stride)
    for start_w in range(0, max(1, n - eff_win + 1), eff_stride):
        end_w = min(n, start_w + eff_win)
        c0 = word_matches[start_w].start()
        c1 = word_matches[end_w - 1].end()
        while c1 < len(text) and text[c1] in ".!?…\"')];:":
            c1 += 1
        sections.append((c0, c1, text[c0:c1]))

    last_end_char = sections[-1][1] if sections else 0
    if last_end_char < word_matches[-1].end():
        start_w = max(0, n - eff_win)
        c0 = word_matches[start_w].start()
        c1 = len(text)
        if not sections or c0 > sections[-1][0]:
            sections.append((c0, c1, text[c0:c1]))
    return sections


def _ai_label_idx(id2label: dict) -> int:
    for idx_k, lbl in (id2label or {}).items():
        low = str(lbl).lower()
        if any(t in low for t in ("ai", "fake", "machine", "generated", "chatgpt", "label_1")):
            if "human" not in low:
                return int(idx_k)
    return 1


@torch.inference_mode()
def _run_fast_roberta_classifier(
    text: str,
    sections: List[Tuple[int, int, str]],
    page_starts: Optional[List[int]],
    progress: Optional[ProgressCb],
    cancelled: Optional[CancelCb],
    deadline: Optional[float] = None,
) -> Tuple[float, List[dict], List[float], dict, bool]:
    """Score EVERY section individually with batched RoBERTa (`batch_size=8`) so no sections share flat fallback scores."""
    work_sections = sections
    n_sec = len(work_sections)
    batch_size = 8

    with manager.inference_lock:
        try:
            check_deadline(deadline, cancelled)
            if progress:
                progress(0, n_sec, "loading_models")
            res = manager.get_seq_classifier(config.TEXT_CLASSIFIER)
            ai_idx = _ai_label_idx(getattr(res.model.config, "id2label", {}))
            param_dtype = next(res.model.parameters()).dtype
            chunks: List[dict] = []
            sec_probs: List[float] = []
            weights: List[int] = []

            for b_start in range(0, n_sec, batch_size):
                check_deadline(deadline, cancelled)
                b_end = min(n_sec, b_start + batch_size)
                batch = work_sections[b_start:b_end]
                log.info("[RoBERTa] Scoring sections %d..%d/%d...", b_start + 1, b_end, n_sec)
                if progress:
                    progress(b_start, n_sec, "classifying")
                enc = res.processor(
                    [seg for _, _, seg in batch],
                    return_tensors="pt",
                    truncation=True,
                    max_length=384,
                    padding=True,
                )
                enc = {
                    k: v.to(device=res.device, dtype=param_dtype)
                    if v.is_floating_point()
                    else v.to(device=res.device)
                    for k, v in enc.items()
                }
                logits = res.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                attn_lens = enc["attention_mask"].sum(dim=-1).cpu().tolist() if "attention_mask" in enc else [256] * len(batch)

                for j, (c0, c1, seg) in enumerate(batch):
                    idx = b_start + j
                    p_ai = round(float(probs[j, ai_idx]) * 100.0, 1)
                    sec_probs.append(p_ai)
                    w_cnt = max(1, len(_WORD_RE.findall(seg)))
                    weights.append(w_cnt)
                    chunk = {
                        "index": idx + 1,
                        "tokens": int(attn_lens[j]),
                        "words": w_cnt,
                        "char_start": c0,
                        "char_end": c1,
                        "ai_probability": p_ai,
                        "verdict": calibration.standardized_verdict(p_ai, low_confidence=False),
                        "excerpt": re.sub(r"\s+", " ", seg).strip()[:240],
                        "text": seg[:1200],
                    }
                    if page_starts:
                        chunk["page_start"] = bisect.bisect_right(page_starts, c0)
                        chunk["page_end"] = bisect.bisect_right(page_starts, max(c0, c1 - 1))
                    chunks.append(chunk)

            if progress:
                progress(n_sec, n_sec, "finalizing")
            total_w = sum(weights) or 1
            mean_pct = sum(p * w for p, w in zip(sec_probs, weights)) / total_w
            mdl_info = {
                "engine": "roberta_classifier",
                "classifier": res.repo_id,
                "observer": res.repo_id,
                "performer": "stylometry-fusion",
                "device": res.device,
                "dtype": res.dtype,
            }
            return round(mean_pct, 1), chunks, sec_probs, mdl_info, False
        finally:
            manager.release_all()


def _interpolate_window_neural(sec_mid: float, window_reports: List[dict], fallback_pct: float) -> float:
    """Smoothly linearly interpolate neural % between left & right Dual-LM anchor windows."""
    if not window_reports:
        return fallback_pct
    ordered = sorted(window_reports, key=lambda w: w.get("char_mid", 0.0))
    if sec_mid <= ordered[0]["char_mid"]:
        return float(ordered[0]["neural_ai_pct"])
    if sec_mid >= ordered[-1]["char_mid"]:
        return float(ordered[-1]["neural_ai_pct"])
    for i in range(len(ordered) - 1):
        w0, w1 = ordered[i], ordered[i + 1]
        m0, m1 = float(w0["char_mid"]), float(w1["char_mid"])
        if m0 <= sec_mid <= m1:
            alpha = (sec_mid - m0) / max(1.0, m1 - m0)
            return (1.0 - alpha) * float(w0["neural_ai_pct"]) + alpha * float(w1["neural_ai_pct"])
    return fallback_pct


def _section_forensic_delta(c0: int, c1: int, cliches: List[dict], human_arts: List[dict]) -> float:
    """Local +/- adjustment from exact AI clichés vs organic human artifacts inside `[c0, c1]`."""
    n_cl = sum(1 for x in cliches if c0 <= x["char_start"] <= c1)
    n_hu = sum(1 for x in human_arts if c0 <= x["char_start"] <= c1)
    return min(16.0, 6.0 * n_cl) - min(18.0, 7.5 * n_hu)


def _map_tokens_to_sections(
    sections: List[Tuple[int, int, str]],
    offsets: List[Tuple[int, int]],
    tok_ai: np.ndarray,
    tok_seen: np.ndarray,
    window_reports: List[dict],
    prior_pct: float,
    stylo_pct: float,
    text_lang: str,
    page_starts: Optional[List[int]],
    roberta_sec_probs: Optional[List[float]] = None,
    ai_cliches: Optional[List[dict]] = None,
    human_artifacts: Optional[List[dict]] = None,
) -> List[dict]:
    """Compute distinct, locally sensitive AI probability for every section in the heatmap."""
    tok_mid = np.array([(c0 + c1) * 0.5 for c0, c1 in offsets], dtype=np.float64)
    chunks: List[dict] = []
    cliches = ai_cliches or []
    h_arts = human_artifacts or []
    rob_mean = float(np.mean(roberta_sec_probs)) if roberta_sec_probs else 0.0

    for idx, (c0, c1, seg) in enumerate(sections):
        mask = tok_seen & (tok_mid >= c0) & (tok_mid <= c1)
        sec_stylo, _, _ = compute_text_stylometry(seg, text_lang)
        sec_mid = (c0 + c1) * 0.5

        if mask.any():
            lm_local = float(tok_ai[mask].mean()) * 100.0
            n_tok = int(mask.sum())
        else:
            lm_local = _interpolate_window_neural(sec_mid, window_reports, prior_pct)
            n_tok = len(_WORD_RE.findall(seg))

        sec_neural = 0.78 * lm_local + 0.22 * prior_pct
        if roberta_sec_probs is not None and idx < len(roberta_sec_probs):
            # Zero-centered local RoBERTa variation adds per-section contrast without dragging modern LLM scores down
            rob_p = roberta_sec_probs[idx]
            rob_contrast = max(-10.0, min(14.0, 0.18 * (rob_p - rob_mean)))
            sec_neural = max(1.0, min(99.0, sec_neural + rob_contrast))

        delta = _section_forensic_delta(c0, c1, cliches, h_arts)
        sec_prob = calibration.fuse_scores(sec_neural, sec_stylo) + delta
        sec_prob = round(max(1.0, min(99.0, sec_prob)), 1)

        chunk = {
            "index": idx + 1,
            "tokens": n_tok,
            "words": len(_WORD_RE.findall(seg)),
            "char_start": c0,
            "char_end": c1,
            "ai_probability": round(sec_prob, 1),
            "verdict": calibration.standardized_verdict(sec_prob, low_confidence=False),
            "excerpt": re.sub(r"\s+", " ", seg).strip()[:240],
            "text": seg[:1200],
        }
        if page_starts:
            chunk["page_start"] = bisect.bisect_right(page_starts, c0)
            chunk["page_end"] = bisect.bisect_right(page_starts, max(c0, c1 - 1))
        chunks.append(chunk)
    return chunks


def analyze_text(
    text: str,
    mode: str = config.DEFAULT_MODE,
    page_starts: Optional[List[int]] = None,
    unit: str = "page",
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
    deadline: Optional[float] = None,
    precleaned_latex: Optional[dict] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    t0 = time.time()
    if deadline is None:
        deadline = t0 + config.ANALYSIS_TIMEOUT_SECONDS
    clean = text.replace("\r\n", "\n").strip()
    if not clean:
        raise ValueError("empty_input")

    latex_meta = precleaned_latex
    if latex_meta is None and latex_cleaner.is_latex_source(clean):
        clean, latex_meta = latex_cleaner.clean_latex_to_prose(clean)
        if not clean:
            raise ValueError("empty_input")

    # Markdown preprocessor + Table / File-List / Garbled-OCR Input Guardrail
    md_cleaned, text_quality = text_cleaner.preprocess_text_input(clean)
    if page_starts is None or text_quality.get("markdown_cleaned"):
        if md_cleaned:
            if text_quality.get("markdown_cleaned") and page_starts is not None:
                page_starts = None  # Markdown stripping shifted offsets
            clean = md_cleaned

    text_lang = detect_text_language(clean)
    stylo_score, stylo_metrics, stylo_bullets = compute_text_stylometry(clean, text_lang)
    n_words = stylo_metrics["word_count"]

    warnings: List[dict] = []
    if latex_meta:
        warnings.append(warning_payload("latex_cleaned"))
    if text_quality.get("markdown_cleaned"):
        warnings.append(warning_payload("markdown_cleaned"))

    # Guardrail 1: Fragmented Table / File-Extension List / Noisy OCR Input
    if text_quality.get("is_fragmented_or_noisy"):
        warnings.insert(0, warning_payload("fragmented_input"))
        input_warn = text_quality["input_warning"]
        return {
            "mode": mode,
            "mode_label": MODE_NAMES[mode],
            "badge": BADGES[mode],
            "detected_language": text_lang,
            "low_confidence": True,
            "is_fragmented_or_noisy": True,
            "input_warning": input_warn,
            "text_quality": text_quality,
            "ai_probability": None,
            "neural_score": None,
            "heuristic_score": stylo_score,
            "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
            "verdict": calibration.standardized_verdict(None, low_confidence=True),
            "score": None,
            "signals": {},
            "stylometry": stylo_metrics,
            "chunks": [],
            "sections": [],
            "stats": {
                "total_words": n_words,
                "total_tokens": n_words,
                "analyzed_chunks": 0,
                "total_chunks": 0,
                "sampled": False,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            "reasons": [
                input_warn,
                *stylo_bullets,
            ],
            "forensic_evidence": forensic_evidence.extract_forensic_evidence(
                clean, [], None, page_starts=page_starts, unit=unit
            ),
            "latex": latex_meta,
            "warnings": warnings,
        }

    # Guardrail 2: Data Sufficiency (< 60 words)
    if n_words < config.MIN_TEXT_WORDS:
        warnings.append(warning_payload("low_confidence_text"))
        return {
            "mode": mode,
            "mode_label": MODE_NAMES[mode],
            "badge": BADGES[mode],
            "detected_language": text_lang,
            "low_confidence": True,
            "is_fragmented_or_noisy": False,
            "input_warning": warning_payload("low_confidence_text")["label"],
            "text_quality": text_quality,
            "ai_probability": None,
            "neural_score": None,
            "heuristic_score": stylo_score,
            "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
            "verdict": calibration.standardized_verdict(None, low_confidence=True),
            "score": None,
            "signals": {},
            "stylometry": stylo_metrics,
            "chunks": [],
            "sections": [],
            "stats": {
                "total_words": n_words,
                "total_tokens": n_words,
                "analyzed_chunks": 0,
                "total_chunks": 0,
                "sampled": False,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            "reasons": [
                L(
                    f"Metin yalnızca {n_words} kelime içeriyor (minimum {config.MIN_TEXT_WORDS} kelime gerekli).",
                    f"Text contains only {n_words} words (minimum {config.MIN_TEXT_WORDS} words required).",
                ),
                *stylo_bullets,
            ],
            "forensic_evidence": forensic_evidence.extract_forensic_evidence(
                clean, [], None, page_starts=page_starts, unit=unit
            ),
            "latex": latex_meta,
            "warnings": warnings,
        }

    stride_w = config.TEXT_SECTION_STRIDE[mode]
    sections = build_word_sections(clean, window_words=config.TEXT_SECTION_WORDS, stride_words=stride_w)
    sec_spans = [(c0, c1) for c0, c1, _ in sections]
    pre_cliches = forensic_evidence.scan_ai_cliches(clean, page_starts=page_starts, section_spans=sec_spans, unit=unit)
    pre_human = forensic_evidence.scan_human_artifacts(clean, page_starts=page_starts, section_spans=sec_spans, unit=unit)

    # Primary Neural Authority in BOTH Fast & Max Accuracy Modes:
    #   Qwen2.5 Dual-LM (Assistant-Conditioned Binoculars + RLHF Perplexity Ratio + Length-Normalized Fast-DetectGPT Curvature),
    #   calibrated natively for English (`text_en_*`) and Turkish (`text_tr_*`).
    #   In English Max Accuracy Mode, RoBERTa runs strictly as a secondary non-vetoing corroboration signal.
    reasons: List[dict] = []
    signals: dict = {}
    raw_bino_score: Optional[float] = None

    pair = config.TEXT_LM[mode]
    approx_m = 1540 if "1.5B" in pair.observer else 500
    size_tag = "15b" if "1.5B" in pair.observer else "05b"
    domain_profile = f"text_{'tr' if text_lang == 'tr' else 'en'}_{size_tag}"

    lm = run_dual_lm_forensics(
        clean,
        pair=pair,
        approx_params_m=approx_m,
        progress=progress,
        cancelled=cancelled,
        deadline=deadline,
        release_after=True,
        domain_key_override=domain_profile,
        use_assistant_prefix=True,
    )
    lm_neural_pct = lm["calibration"]["neural_score"]
    neural_pct = lm_neural_pct
    sig = lm["signals"]
    signals = {**sig, "sub_probabilities": lm["calibration"]["components"]}
    raw_bino_score = sig["binoculars_ratio"]
    sampled = lm["sampled"]
    total_tokens = lm["n_tokens"]
    mdl_info = {
        "engine": "dual_lm_binoculars_fast_detectgpt",
        **lm["models"],
    }

    roberta_pct: Optional[float] = None
    roberta_sec_probs: Optional[List[float]] = None
    if mode == "max" and text_lang == "en":
        try:
            rob_pct, _rob_chunks, rob_sec_p, _, _ = _run_fast_roberta_classifier(
                clean, sections, page_starts, progress=None, cancelled=cancelled, deadline=deadline
            )
            roberta_pct = rob_pct
            roberta_sec_probs = rob_sec_p
            # Asymmetric secondary fusion:
            #   1) NEVER allow an outdated RoBERTa ~0% output to veto modern LLM (Claude/Gemini/GPT-4) Dual-LM signals.
            #   2) NEVER allow a RoBERTa false positive to override a clear Dual-LM Human score (< 44%).
            if lm_neural_pct >= 44.0 and rob_pct > lm_neural_pct:
                w_rob = 0.30 if rob_pct >= 80.0 else 0.18
                neural_pct = round((1.0 - w_rob) * lm_neural_pct + w_rob * rob_pct, 1)
            else:
                neural_pct = lm_neural_pct
            mdl_info["secondary_classifier"] = config.TEXT_CLASSIFIER
            mdl_info["engine"] = "dual_lm_primary_with_secondary_roberta"
            signals["roberta_secondary_ai_pct"] = rob_pct
        except Exception as exc:
            log.warning("Secondary English RoBERTa pass skipped: %r", exc)

    fused_pct = calibration.fuse_scores(neural_pct, stylo_score)
    chunks = _map_tokens_to_sections(
        sections,
        lm["offsets"],
        lm["token_ai_likelihood"],
        lm["token_seen"],
        lm["windows"],
        neural_pct,
        stylo_score,
        text_lang,
        page_starts,
        roberta_sec_probs=roberta_sec_probs,
        ai_cliches=pre_cliches,
        human_artifacts=pre_human,
    )
    reasons.extend([
        L(
            f"Binoculars çapraz-şaşkınlık oranı: {sig['binoculars_ratio']:.4f} "
            f"(log-PPL {sig['observer_log_ppl']:.3f} / X-PPL {sig['cross_log_ppl']:.3f}) → "
            f"%{lm['calibration']['components']['binoculars_ai_pct']} AI sinyali.",
            f"Binoculars cross-perplexity ratio: {sig['binoculars_ratio']:.4f} "
            f"(log-PPL {sig['observer_log_ppl']:.3f} / X-PPL {sig['cross_log_ppl']:.3f}) → "
            f"{lm['calibration']['components']['binoculars_ai_pct']}% AI signal.",
        ),
        L(
            f"Fast-DetectGPT koşullu olasılık eğriliği (d₁₀₀): {sig['fast_detectgpt_curvature_d']:+.2f} → "
            f"%{lm['calibration']['components']['curvature_ai_pct']} AI sinyali.",
            f"Fast-DetectGPT conditional probability curvature (d₁₀₀): {sig['fast_detectgpt_curvature_d']:+.2f} → "
            f"{lm['calibration']['components']['curvature_ai_pct']}% AI signal.",
        ),
    ])
    if "rlhf_nll_ratio" in sig and "rlhf_alignment_ai_pct" in lm["calibration"]["components"]:
        reasons.append(
            L(
                f"RLHF Asistan/Temel model olasılık uyumu (P/O): {sig['rlhf_nll_ratio']:.4f} → "
                f"%{lm['calibration']['components']['rlhf_alignment_ai_pct']} AI hizalanma sinyali.",
                f"RLHF Assistant-to-Base likelihood ratio (P/O): {sig['rlhf_nll_ratio']:.4f} → "
                f"{lm['calibration']['components']['rlhf_alignment_ai_pct']}% AI alignment signal.",
            )
        )
    reasons.append(
        L(
            f"İlk-5 token isabet oranı: %{sig['top5_token_hit_rate'] * 100:.1f} • "
            f"Ortalama log-sıra: {sig['mean_log_rank']:.3f}.",
            f"Top-5 token hit rate: {sig['top5_token_hit_rate'] * 100:.1f}% • "
            f"Mean log-rank: {sig['mean_log_rank']:.3f}.",
        )
    )
    if roberta_pct is not None:
        reasons.append(L(
            f"İkincil RoBERTa destek sinyali: %{roberta_pct} (birincil Dual-LM otoritesi: %{lm_neural_pct} → nöral %{neural_pct}).",
            f"Secondary RoBERTa corroboration signal: {roberta_pct}% (primary Dual-LM authority: {lm_neural_pct}% → neural {neural_pct}%).",
        ))

    if sampled:
        warnings.append(warning_payload("sampled"))

    reasons.append(L(
        f"Kalibre füzyon: %85 Nöral (%{neural_pct}) + %15 İstatistiksel Stilometri (%{stylo_score}) = %{fused_pct}.",
        f"Calibrated fusion: 85% Neural ({neural_pct}%) + 15% Statistical Stylometry ({stylo_score}%) = {fused_pct}%.",
    ))
    reasons.extend(stylo_bullets)
    warnings.append(warning_payload("heuristic_only"))

    style_shift = forensic_evidence.diagnose_style_shift(
        clean, chunks, pre_cliches, pre_human, fused_pct
    )
    evidence_payload = {
        "ai_cliches": pre_cliches,
        "ai_cliche_count": len(pre_cliches),
        "human_artifacts": pre_human,
        "human_artifact_count": len(pre_human),
        "style_shift": style_shift,
    }
    if style_shift["pattern"] == "human_with_ai_polish":
        reasons.insert(0, style_shift["headline"])

    verdict = calibration.standardized_verdict(fused_pct, low_confidence=False)

    return {
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "detected_language": text_lang,
        "low_confidence": False,
        "is_fragmented_or_noisy": False,
        "input_warning": None,
        "text_quality": text_quality,
        "ai_probability": fused_pct,
        "neural_score": neural_pct,
        "heuristic_score": stylo_score,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "models": mdl_info,
        "score": raw_bino_score,
        "signals": signals,
        "stylometry": stylo_metrics,
        "verdict": verdict,
        "chunks": chunks,
        "sections": chunks,
        "forensic_evidence": evidence_payload,
        "latex": latex_meta,
        "reasons": reasons,
        "stats": {
            "total_words": n_words,
            "total_tokens": total_tokens,
            "total_chunks": len(sections),
            "analyzed_chunks": len(chunks),
            "sampled": sampled,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "warnings": warnings,
    }
