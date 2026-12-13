"""Opt-in Hybrid Semantic Deep Analysis (VLM) Engine (`backend/core/vlm_analyzer.py`).

Uses the user's own Gemini API key via lightweight REST calls (`requests` with 25s timeout,
zero heavy SDK dependencies) against `gemini-2.5-flash` (fallback `gemini-flash-latest` -> `gemini-3.5-flash-lite`).

Key Forensic Guarantees:
  1) Off by default â€” zero external network requests unless `enable_vlm=True` and a key is supplied.
  2) Video-Player & Social-Media Screenshot Awareness: Explicitly instructs the VLM to ignore
     YouTube / TikTok / Instagram Reels / X player chrome, timelines, icons, captions, watermarks,
     and black letterbox bars, evaluating ONLY the interior photographic/video scene.
  3) Handles Gemini 2.5 Flash `thought` parts cleanly so thinking traces never corrupt JSON extraction.
  4) Never fails silently: returns exact localized `{tr, en}` `error_message` on invalid key,
     quota/rate-limit, timeout, or network failure while preserving full local forensics.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import List, Optional, Tuple

import requests
from PIL import Image

from core import config
from core.i18n import L, warning_payload

log = logging.getLogger("core.vlm")

VALID_CATEGORIES = {
    "authentic_photo",
    "ai_generated",
    "ai_video_frame",
    "manipulated_meme_or_composite",
    "digital_ui_screenshot",
}

CATEGORY_LABELS = {
    "authentic_photo": L("Gerçek Fotoğraf / Doğal Sahne", "Authentic Photo / Natural Scene"),
    "ai_generated": L("Yapay Zekâ Üretimi Görsel", "AI-Generated Image"),
    "ai_video_frame": L("Yapay Zekâ Üretimi Video Karesi", "AI-Generated Video Frame"),
    "manipulated_meme_or_composite": L("Manipüle Edilmiş / Montaj / Meme", "Manipulated / Composite / Meme"),
    "digital_ui_screenshot": L("Saf Dijital Arayüz / Yazılım Ekranı", "Pure Digital UI / Software Screen"),
}

_FORENSIC_PROMPT = """You are a senior digital media & AI-video forensic analyst.
Inspect the image carefully and return STRICT JSON ONLY matching the exact schema below (no markdown fences).

CRITICAL VIDEO-SCREENSHOT & SOCIAL-MEDIA RULE:
If the input is a screenshot of a video player (YouTube, TikTok, Instagram Reels, X/Twitter, Facebook, mobile screen capture, media player) or social media post, IGNORE surrounding player chrome, timelines, play/pause buttons, like/comment/share icons, usernames, captions, subtitles, watermarks, and black/dark letterbox barsâ€”focus STRICTLY on the photographic or video scene inside the frame!
Only use category "digital_ui_screenshot" if the image is genuinely just a software UI, code editor, table, text document, or chat window WITHOUT an interior photographic/video scene.

Evaluate semantic, physical, anatomical, and generative consistency:
- Absurd or physically impossible animal/human actions (e.g., an animal holding/aiming firearms, driving, impossible stunts, staged meme composites).
- Anatomical & geometric defects (extra/fused fingers, asymmetric pupils/teeth, warped limbs, impossible reflections/shadows, gravity violations).
- AI video & diffusion artifacts (morphing/melting background objects, garbled gibberish signage/watermarks, uncanny plastic skin/fur sheen, pasted composite edges with mismatched lighting or compression).

Return JSON with this exact structure (provide BOTH concise Turkish "tr" and English "en" text so bilingual forensic reports work natively):
{
  "scene_summary_tr": "1-2 cümlelik net Türkçe sahne özeti (oynatıcı arayüzünü değil sahneyi anlatın)",
  "scene_summary_en": "1-2 sentence concise English description of what is happening in the scene",
  "category": "authentic_photo | ai_generated | ai_video_frame | manipulated_meme_or_composite | digital_ui_screenshot",
  "semantic_ai_probability": 0,
  "anomalies": [
    {
      "tr": "Somut fiziksel/anatomik/montaj/AI video anomalisi (Türkçe)",
      "en": "Concrete physical/anatomical/composite/AI-video anomaly (English)"
    }
  ]
}

Scoring guide for `semantic_ai_probability` (integer 0 to 100):
- 0..25: Genuine unmanipulated real-world photograph or authentic real video frame with natural physics/anatomy.
- 35..59: Ambiguous / heavily degraded / mild editing or uncertain origin.
- 65..100: High likelihood of AI generation, AI video frame (Sora/Runway/Kling/Veo/Pika/Midjourney/Flux/SDXL), or semantically impossible manipulated composite/meme (e.g., cat holding a shotgun -> 88..98).
If the scene looks completely authentic with no anomalies, return `"anomalies": []`.
"""


def _encode_image_for_vlm(pil_img: Image.Image, max_side: int = 1280) -> Tuple[str, str]:
    """Encode image for Gemini Vision REST API.
    Preserves lossless PNG on small (<512px) thumbnails so low-res images suffer zero extra JPEG blur.
    """
    im = pil_img.convert("RGB")
    w, h = im.size
    if max(w, h) <= 512:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return "image/png", base64.b64encode(buf.getvalue()).decode("ascii")

    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize(
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_api_error_message(resp: requests.Response) -> str:
    try:
        j = resp.json()
        msg = (j.get("error") or {}).get("message") or ""
        if msg:
            return str(msg).strip()[:220]
    except Exception:
        pass
    txt = re.sub(r"\s+", " ", (resp.text or "")).strip()
    return txt[:180] if txt else f"HTTP {resp.status_code}"


def _extract_json_dict(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Scan balanced {...} blocks from the end so any preceding prose/thought braces never corrupt parsing
    decoder = json.JSONDecoder()
    brace_positions = [m.start() for m in re.finditer(r"\{", cleaned)]
    for pos in reversed(brace_positions):
        try:
            obj, _ = decoder.raw_decode(cleaned[pos:])
            if isinstance(obj, dict) and ("semantic_ai_probability" in obj or "category" in obj):
                return obj
        except Exception:
            continue
    for pos in brace_positions:
        try:
            obj, _ = decoder.raw_decode(cleaned[pos:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    raise ValueError("No valid JSON object found in VLM response")


def _build_vlm_failure(err_key: str, tr_msg: str, en_msg: str, detail: str = "") -> dict:
    err_lbl = L(tr_msg, en_msg)
    return {
        "enabled": True,
        "used": False,
        "error_key": err_key,
        "detail": detail,
        "error_message": err_lbl,
        "warning": err_lbl,
        "warning_payload": {"key": err_key, "label": err_lbl},
    }


def analyze_image_with_vlm(
    pil_img: Image.Image,
    api_key: Optional[str],
    lang: str = "tr",
    context_hint: str = "image",
) -> dict:
    """Call Gemini Vision REST API (`gemini-2.5-flash` -> fallback `gemini-flash-latest`) with 25s timeout."""
    key = (api_key or "").strip()
    req_lang = "en" if (lang or "").lower().startswith("en") else "tr"

    if not key or len(key) < 12:
        base_w = warning_payload("vlm_missing_key")["label"]
        return _build_vlm_failure("vlm_missing_key", base_w["tr"], base_w["en"], detail="missing_api_key")

    mime_type, img_b64 = _encode_image_for_vlm(pil_img)
    hint_line = (
        f"\nContext note: This image ({pil_img.width}x{pil_img.height}px) is the sharpest keyframe extracted from a video file."
        if context_hint == "video_keyframe"
        else f"\nContext note: This image ({pil_img.width}x{pil_img.height}px) was uploaded or captured via screen selection."
    )

    # Canonical Gemini v1beta REST JSON structure (`inlineData` / `mimeType`)
    base_contents = [
        {
            "role": "user",
            "parts": [
                {"text": _FORENSIC_PROMPT + hint_line},
                {"inlineData": {"mimeType": mime_type, "data": img_b64}},
            ],
        }
    ]

    last_err_key = "vlm_unavailable"
    last_detail = ""
    last_api_msg = ""

    for model_name in config.VLM_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        gen_cfg: dict = {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        }
        # Disable thinking budget on 2.5-flash for fast, clean JSON output (safe fallback if rejected)
        if "2.5-flash" in model_name:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload = {"contents": base_contents, "generationConfig": gen_cfg}

        try:
            resp = requests.post(
                url,
                params={"key": key},
                json=payload,
                timeout=config.VLM_TIMEOUT_SECONDS,
            )
            # If a model revision dislikes thinkingConfig, retry once without thinkingConfig
            if resp.status_code == 400 and "thinkingconfig" in resp.text[:400].lower():
                gen_cfg.pop("thinkingConfig", None)
                resp = requests.post(
                    url,
                    params={"key": key},
                    json={"contents": base_contents, "generationConfig": gen_cfg},
                    timeout=config.VLM_TIMEOUT_SECONDS,
                )
        except requests.Timeout:
            log.warning("Gemini VLM timed out on %s", model_name)
            last_err_key = "vlm_unavailable"
            last_detail = f"{model_name}: timeout ({config.VLM_TIMEOUT_SECONDS:.0f}s)"
            last_api_msg = "Request timed out"
            continue
        except requests.RequestException as exc:
            log.warning("Gemini VLM network error on %s: %r", model_name, exc)
            return _build_vlm_failure(
                "vlm_unavailable",
                f"Gemini VLM Ağ Hatası ({type(exc).__name__}): Sunucuya bağlanılamadı; yerel piksel analizi sonuçları gösteriliyor.",
                f"Gemini VLM Network Error ({type(exc).__name__}): Could not reach API; showing local pixel analysis results.",
                detail=type(exc).__name__,
            )

        if resp.status_code in (400, 401, 403):
            api_msg = _extract_api_error_message(resp)
            low_body = (resp.text[:500] + " " + api_msg).lower()
            if (
                "api_key_invalid" in low_body
                or "api key not valid" in low_body
                or "api key expired" in low_body
                or "permission_denied" in low_body
                or resp.status_code in (401, 403)
            ):
                return _build_vlm_failure(
                    "vlm_invalid_key",
                    f"Gemini API Anahtarı Hatası (HTTP {resp.status_code}): {api_msg}",
                    f"Gemini API Key Error (HTTP {resp.status_code}): {api_msg}",
                    detail=f"HTTP {resp.status_code}",
                )
            log.warning("Gemini VLM HTTP %d on %s: %s", resp.status_code, model_name, api_msg)
            last_detail = f"{model_name} HTTP {resp.status_code}"
            last_api_msg = api_msg
            continue

        if resp.status_code == 404:
            last_detail = f"{model_name} HTTP 404"
            last_api_msg = _extract_api_error_message(resp)
            continue

        if resp.status_code == 429:
            api_msg = _extract_api_error_message(resp)
            log.warning("Gemini VLM HTTP 429 on %s (trying fallback model): %s", model_name, api_msg)
            last_err_key = "vlm_unavailable"
            last_detail = f"{model_name} HTTP 429"
            last_api_msg = api_msg
            continue

        if resp.status_code >= 500:
            last_err_key = "vlm_unavailable"
            last_detail = f"{model_name} HTTP {resp.status_code}"
            last_api_msg = _extract_api_error_message(resp)
            continue

        try:
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                block_reason = ((data.get("promptFeedback") or {}).get("blockReason")) or "no_candidates"
                last_detail = f"{model_name}: {block_reason}"
                last_api_msg = f"Response blocked or empty ({block_reason})"
                continue

            parts = (candidates[0].get("content") or {}).get("parts") or []
            # Filter out Gemini 2.5 thinking parts (`"thought": true`) so only the JSON answer part is parsed!
            answer_parts = [p for p in parts if not p.get("thought") and p.get("text")]
            if not answer_parts:
                answer_parts = [p for p in parts if p.get("text")]

            raw_text = "\n".join(str(p.get("text", "")) for p in answer_parts).strip()
            if not raw_text:
                finish_reason = candidates[0].get("finishReason") or "empty_parts"
                last_detail = f"{model_name}: {finish_reason}"
                last_api_msg = f"Empty model output ({finish_reason})"
                continue

            parsed = _extract_json_dict(raw_text)
            cat = str(parsed.get("category") or "authentic_photo").strip().lower()
            if cat not in VALID_CATEGORIES:
                cat = "ai_generated" if float(parsed.get("semantic_ai_probability") or 0) >= 60 else "authentic_photo"

            sem_prob = round(max(0.0, min(100.0, float(parsed.get("semantic_ai_probability") or 0.0))), 1)

            sum_tr = str(parsed.get("scene_summary_tr") or parsed.get("scene_summary") or "").strip()
            sum_en = str(parsed.get("scene_summary_en") or parsed.get("scene_summary") or "").strip()
            if not sum_tr and sum_en:
                sum_tr = sum_en
            if not sum_en and sum_tr:
                sum_en = sum_tr
            scene_summary = L(sum_tr or "Sahne Özeti üretildi.", sum_en or "Scene summary generated.")

            raw_anoms = parsed.get("anomalies") or []
            anomalies: List[dict] = []
            for item in raw_anoms[:8]:
                if isinstance(item, dict):
                    atr = str(item.get("tr") or item.get("en") or "").strip()
                    aen = str(item.get("en") or item.get("tr") or "").strip()
                    if atr or aen:
                        anomalies.append(L(atr or aen, aen or atr))
                elif isinstance(item, str) and item.strip():
                    s = item.strip()
                    anomalies.append(L(s, s))

            log.info(
                "[VLM %s] SUCCESS on %dx%d image: category=%s semantic_ai=%.1f%% anomalies=%d",
                model_name, pil_img.width, pil_img.height, cat, sem_prob, len(anomalies),
            )
            return {
                "enabled": True,
                "used": True,
                "model": model_name,
                "category": cat,
                "category_label": CATEGORY_LABELS[cat],
                "semantic_ai_probability": sem_prob,
                "scene_summary": scene_summary,
                "scene_summary_text": scene_summary[req_lang],
                "anomalies": anomalies,
                "error_key": None,
                "error_message": None,
                "warning": None,
            }
        except Exception as exc:
            log.warning("Failed to parse Gemini VLM JSON from %s: %r", model_name, exc)
            last_detail = f"{model_name}: {type(exc).__name__}"
            last_api_msg = str(exc)[:160]
            continue

    msg_suffix = f" ({last_detail}: {last_api_msg})" if (last_detail or last_api_msg) else ""
    return _build_vlm_failure(
        last_err_key,
                f"Anlamsal Derin Analiz (Gemini VLM) tamamlanamadı{msg_suffix}. Yerel piksel analizi sonuçları gösteriliyor.",
        f"Semantic Deep Analysis (Gemini VLM) could not complete{msg_suffix}. Showing local pixel analysis results.",
        detail=last_detail,
    )


def fuse_vlm_with_local_image(
    local_fused_pct: float,
    vlm_res: dict,
    low_resolution: bool = False,
    letterbox_cropped: bool = False,
    high_compression_or_ela: bool = False,
    local_is_ui: bool = False,
) -> Tuple[float, bool]:
    """Fuse VLM semantic score with local pixel/forensic score.

    When `low_resolution` (<300px) is True, pixel-based classifiers are unreliable, so VLM is given
    primary authority (90% weight) for both `ai_probability` and the final verdict band.
    """
    sem_p = float(vlm_res["semantic_ai_probability"])
    cat = vlm_res["category"]

    is_synthetic_or_edited = cat in ("ai_generated", "ai_video_frame", "manipulated_meme_or_composite")
    # Whenever VLM succeeds on a <300px image (or detects a real/synthetic/meme scene), bypass low-res/UI downgrade!
    override_block = low_resolution or is_synthetic_or_edited or (cat == "authentic_photo")

    if low_resolution:
        # Primary authority to VLM on <300px thumbnails/memes
        w_vlm = 0.90
        blended = w_vlm * sem_p + (1.0 - w_vlm) * float(local_fused_pct)
        if sem_p >= 62.0:
            blended = max(blended, 0.94 * sem_p + 0.06 * float(local_fused_pct))
        elif sem_p <= 30.0 and not is_synthetic_or_edited:
            blended = min(blended, 0.94 * sem_p + 0.06 * float(local_fused_pct))
    else:
        pixel_degraded = letterbox_cropped or high_compression_or_ela or local_is_ui
        w_vlm = 0.80 if pixel_degraded else 0.65
        blended = w_vlm * sem_p + (1.0 - w_vlm) * float(local_fused_pct)
        if is_synthetic_or_edited and sem_p >= 70.0:
            blended = max(blended, 0.86 * sem_p + 0.14 * float(local_fused_pct))
        elif cat == "authentic_photo" and sem_p <= 22.0 and pixel_degraded:
            blended = min(blended, 0.84 * sem_p + 0.16 * float(local_fused_pct))

    return round(max(0.0, min(100.0, blended)), 1), override_block


