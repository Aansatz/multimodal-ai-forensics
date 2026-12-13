"""Comprehensive end-to-end verification suite for Multimodal AI Forensics v2.1."""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import sys
import tempfile
import time

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:8000"
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"


def check(name: str, ok: bool, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" -> {detail}" if detail else ""), flush=True)
    return bool(ok)


def build_low_res_thumbnail(w: int = 203, h: int = 179) -> bytes:
    """Generate a heavily compressed 203x179 social-media thumbnail JPEG."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip(90 + 70 * np.sin(xx / 18.0) + rng.normal(0, 18, (h, w)), 0, 255)
    g = np.clip(110 + 60 * np.cos(yy / 15.0) + rng.normal(0, 18, (h, w)), 0, 255)
    b = np.clip(130 + 50 * np.sin((xx + yy) / 22.0) + rng.normal(0, 18, (h, w)), 0, 255)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=52)
    return buf.getvalue()


def build_letterboxed_video_screenshot() -> bytes:
    """Generate a 960x540 paused video-player screenshot: black top/bottom letterbox bars (33% height)
    + rich colorful high-variance photographic interior scene (960x360).
    """
    w, h = 960, 540
    bar_h = 90  # 180 / 540 = 33.3% black letterbox bars (>10% threshold)
    arr = np.zeros((h, w, 3), dtype=np.uint8)  # pure black top & bottom bars

    rng = np.random.default_rng(7)
    ih = h - 2 * bar_h  # 360px (>300px)
    yy, xx = np.mgrid[0:ih, 0:w]
    r = np.clip(120 + 85 * np.sin(xx / 29.0) * np.cos(yy / 23.0) + rng.normal(0, 28, (ih, w)), 10, 250)
    g = np.clip(115 + 80 * np.cos(xx / 37.0) + 35 * np.sin(yy / 13.0) + rng.normal(0, 28, (ih, w)), 10, 250)
    b = np.clip(130 + 75 * np.sin((xx - yy) / 31.0) + rng.normal(0, 28, (ih, w)), 10, 250)
    arr[bar_h : h - bar_h, :, :] = np.stack([r, g, b], axis=-1).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def build_dark_ui_table_screenshot() -> bytes:
    """Generate a pure dark-mode GitHub/IDE UI table screenshot."""
    w, h = 960, 540
    im = Image.new("RGB", (w, h), (13, 17, 23))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("consola.ttf", 18)
        font_bold = ImageFont.truetype("arialbd.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        font_bold = font

    dr.rectangle([0, 0, w, 54], fill=(22, 27, 34))
    dr.line([0, 54, w, 54], fill=(48, 54, 61), width=2)
    dr.text((22, 16), "ai-forensics-local / backend / analyzers", fill=(230, 237, 243), font=font_bold)

    tx0, ty0, tx1, ty1 = 36, 92, w - 36, h - 48
    dr.rectangle([tx0, ty0, tx1, ty0 + 44], fill=(22, 27, 34), outline=(48, 54, 61), width=2)
    dr.rectangle([tx0, ty0 + 44, tx1, ty1], fill=(13, 17, 23), outline=(48, 54, 61), width=2)

    cols = [tx0, tx0 + 330, tx0 + 520, tx0 + 700, tx1]
    headers = ["File Name", "Format", "Status", "Latency"]
    for ci in range(4):
        dr.text((cols[ci] + 16, ty0 + 12), headers[ci], fill=(139, 148, 158), font=font_bold)
        if ci > 0:
            dr.line([cols[ci], ty0, cols[ci], ty1], fill=(48, 54, 61), width=1)

    rows = [
        ("vlm_analyzer.py", ".py", "Opt-In VLM", "1.8 s"),
        ("github_forensics.py", ".py", "20 Commits", "2.9 s"),
        ("image_forensics.py", ".py", "ELA + Crop", "1.4 s"),
        ("video_forensics.py", ".mp4", "Sharpest KF", "8.2 s"),
        ("report_exporter.js", ".js", "HTML / PDF", "0.1 s"),
    ]
    for ri, row in enumerate(rows):
        ry = ty0 + 44 + ri * 58
        if ri > 0:
            dr.line([tx0, ry, tx1, ry], fill=(48, 54, 61), width=1)
        for ci, cell in enumerate(row):
            color = (88, 166, 255) if ci == 0 else (201, 209, 217)
            dr.text((cols[ci] + 16, ry + 18), cell, fill=color, font=font)

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def build_synthetic_blur_vs_sharp_video() -> bytes:
    """Create a 15-frame MP4 video containing black fades, heavily blurred frames, and ultra-sharp frames."""
    w, h, fps = 480, 320, 10.0
    with tempfile.TemporaryDirectory() as tmp:
        vpath = os.path.join(tmp, "smart_kf_test.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(vpath, fourcc, fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError("OpenCV VideoWriter failed to open mp4v")

        for fi in range(15):
            if fi in (0, 14):
                # All-black fade frames (should be rejected by brightness validity)
                bgr = np.zeros((h, w, 3), dtype=np.uint8)
            elif fi in (2, 5, 6, 9, 10, 12):
                # Heavily motion/Gaussian blurred frames (low Laplacian variance < 20)
                base = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.circle(base, (120 + fi * 15, 160), 75, (80, 150, 230), -1)
                cv2.rectangle(base, (40, 50), (420, 260), (200, 120, 60), 10)
                bgr = cv2.GaussianBlur(base, (41, 41), 16.0)
            else:
                # Crisp high-frequency sharp frames with distinct scene palettes (Laplacian variance > 500)
                bgr = np.full((h, w, 3), (30 + (fi * 17) % 140, 60, 100 + (fi * 23) % 130), dtype=np.uint8)
                # Crisp high-contrast checkerboard & fine geometric edges
                for y in range(24, h - 24, 16):
                    for x in range(24, w - 24, 16):
                        if ((x // 16) + (y // 16) + fi) % 2 == 0:
                            bgr[y : y + 14, x : x + 14] = (235, 240, 245)
                cv2.putText(bgr, f"SHARP FRAME #{fi}", (42, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 220, 90), 3)
            vw.write(bgr)
        vw.release()
        with open(vpath, "rb") as f:
            return f.read()


def verify_extension_files() -> bool:
    ok = True
    manifest = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    ok &= check("Extension Manifest V3", manifest.get("manifest_version") == 3)

    html = (EXT / "sidepanel.html").read_text(encoding="utf-8")
    tabs = re.findall(r'class="tab[^"]*"\s+data-tab="([^"]+)"', html)
    ok &= check("Extension 6 Tabs intact", tabs == ["text", "image", "code", "audio", "video", "capture"], str(tabs))

    ok &= check(
        "Report Exporter & CSP-safe Print files present",
        (EXT / "report_exporter.js").exists()
        and (EXT / "report_print.html").exists()
        and (EXT / "report_print.js").exists()
        and 'src="report_exporter.js"' in html,
    )

    # Verify VLM opt-in switch exists in both #tab-video and #tpl-pane (powering #tab-image AND #tab-capture!)
    vlm_toggles_in_html = len(re.findall(r'class="vlm-toggle-cb"', html))
    ok &= check("VLM opt-in switch mounted in Video + reusable Image/Screenshot template", vlm_toggles_in_html == 2, f"templates={vlm_toggles_in_html}")

    i18n_src = (EXT / "i18n.js").read_text(encoding="utf-8")
    strip_c = lambda s: re.sub(r"^\s*//.*$", "", s, flags=re.MULTILINE)
    tr_b = strip_c(i18n_src.split("tr: {")[1].split("\n  },\n  en: {")[0])
    en_b = strip_c(i18n_src.split("\n  },\n  en: {")[1].split("\n  },\n};")[0])
    key_re = re.compile(r"(?:^\s*|,\s*)([A-Za-z][A-Za-z0-9_]*)\s*:\s*\"", re.MULTILINE)
    tr_keys, en_keys = set(key_re.findall(tr_b)), set(key_re.findall(en_b))
    diff = tr_keys ^ en_keys
    ok &= check("Extension TR/EN i18n 100% parity", tr_keys == en_keys, f"{len(tr_keys)} keys" if not diff else f"diff={diff}")

    used = set(re.findall(r'data-i18n(?:-(?:html|title|placeholder))?="([^"]+)"', html))
    for jsf in ("app.js", "render.js", "api.js", "report_exporter.js"):
        src = (EXT / jsf).read_text(encoding="utf-8")
        used.update(re.findall(r'\bt\(\s*"([^"]+)"', src))
        used.update(re.findall(r'setBusy\(\s*"([^"]+)"', src))
        used.update(re.findall(r'bindText\([^,]+,\s*"([^"]+)"', src))
    missing_keys = used - tr_keys
    ok &= check("All referenced i18n keys exist", not missing_keys, str(missing_keys) if missing_keys else f"{len(used)} keys verified")

    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    app_src = (EXT / "app.js").read_text(encoding="utf-8")
    queried_ids = set(re.findall(r'\$\(\s*"#([A-Za-z0-9_-]+)"', app_src))
    queried_ids.update(re.findall(r'getElementById\(\s*"([A-Za-z0-9_-]+)"', app_src))
    missing_ids = queried_ids - html_ids
    ok &= check("All DOM #id selectors match HTML", not missing_ids, str(missing_ids) if missing_ids else f"{len(queried_ids)} IDs")
    return ok


def main() -> int:
    ok = verify_extension_files()

    h0 = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check("GET /health", h0.get("status") == "ok", f"v{h0.get('version')} avail_ram={h0.get('ram_available_gb')}GB")

    # ------------------------------------------------------------------
    # MANDATORY TEST 1: Low-Res Image (203x179, enable_vlm=False)
    # ------------------------------------------------------------------
    low_jpg = build_low_res_thumbnail(203, 179)
    r_low = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("thumb_203x179.jpg", low_jpg, "image/jpeg")},
        data={"mode": "max", "async_mode": "false", "enable_vlm": "false"},
        timeout=120,
    ).json()
    lw_tr = (r_low.get("low_resolution_warning") or {}).get("tr", "")
    lw_en = (r_low.get("low_resolution_warning") or {}).get("en", "")
    ok &= check(
        "Mandatory #1: Low-Res Image (203x179, VLM OFF -> low_resolution=True, low_confidence=True, NOT Likely Human)",
        r_low.get("low_resolution") is True
        and r_low.get("low_confidence") is True
        and r_low.get("ai_probability") is None
        and (r_low.get("verdict") or {}).get("key") not in ("likely_human", "likely_ai")
        and "203×179" in lw_tr
        and "Semantic Deep Analysis (VLM)" in lw_en
        and isinstance(r_low.get("ela"), dict),
        f"verdict={r_low.get('verdict', {}).get('key')} signal={r_low.get('ai_signal_score')}% ela_mean={r_low.get('ela', {}).get('ela_mean')}",
    )

    # ------------------------------------------------------------------
    # MANDATORY TEST 2: Video-Frame Letterboxed Screenshot vs. Pure UI Screenshot
    # ------------------------------------------------------------------
    lb_png = build_letterboxed_video_screenshot()
    r_lb = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("reels_frame_capture.png", lb_png, "image/png")},
        data={"mode": "fast", "async_mode": "false", "enable_vlm": "false"},
        timeout=120,
    ).json()
    ok &= check(
        "Mandatory #2a: Letterboxed Video-Frame Screenshot -> auto-cropped & NOT blocked as pure UI",
        (r_lb.get("letterbox_crop") or {}).get("cropped") is True
        and r_lb.get("is_screenshot_or_ui") is False
        and r_lb.get("low_resolution") is False
        and (r_lb.get("ui_forensics") or {}).get("contains_photographic_scene") is True,
        f"crop={r_lb.get('letterbox_crop', {}).get('original_size')}->{r_lb.get('letterbox_crop', {}).get('cropped_size')} "
        f"is_ui={r_lb.get('is_screenshot_or_ui')} center_flat={r_lb.get('ui_forensics', {}).get('center_flat_pixel_ratio')}",
    )

    ui_png = build_dark_ui_table_screenshot()
    r_ui = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("github_dark_ui.png", ui_png, "image/png")},
        data={"mode": "max", "async_mode": "false", "enable_vlm": "false"},
        timeout=120,
    ).json()
    ok &= check(
        "Mandatory #2b: Pure Dark-Mode UI/Table Screenshot -> triggers `is_screenshot_or_ui: true`",
        r_ui.get("is_screenshot_or_ui") is True
        and r_ui.get("low_confidence") is True
        and (r_ui.get("verdict") or {}).get("key") == "ui_screenshot",
        f"is_ui={r_ui.get('is_screenshot_or_ui')} verdict={r_ui.get('verdict', {}).get('key')} flat={r_ui.get('ui_forensics', {}).get('flat_pixel_ratio')}",
    )

    # ------------------------------------------------------------------
    # MANDATORY TEST 3: VLM Graceful Fallback (empty key + dummy invalid key)
    # ------------------------------------------------------------------
    r_vlm_empty = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("reels_frame_capture.png", lb_png, "image/png")},
        data={"mode": "fast", "async_mode": "false", "enable_vlm": "true", "gemini_api_key": ""},
        timeout=60,
    ).json()
    warn_keys_empty = [w.get("key") for w in r_vlm_empty.get("warnings", [])]
    ok &= check(
        "Mandatory #3a: VLM Graceful Fallback (empty key -> full local results + localized warning)",
        (r_vlm_empty.get("vlm") or {}).get("enabled") is True
        and (r_vlm_empty.get("vlm") or {}).get("used") is False
        and "vlm_missing_key" in warn_keys_empty
        and bool(r_vlm_empty.get("spectrum_png_base64")),
        f"vlm_err={(r_vlm_empty.get('vlm') or {}).get('error_key')} local_ai={r_vlm_empty.get('ai_probability')}%",
    )

    r_vlm_dummy = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("thumb_230x290.jpg", build_low_res_thumbnail(230, 290), "image/jpeg")},
        data={"mode": "max", "async_mode": "false", "enable_vlm": "true", "gemini_api_key": "AIzaSyDUMMY_INVALID_KEY_FOR_GRACEFUL_TEST"},
        headers={"X-Gemini-Api-Key": "AIzaSyDUMMY_INVALID_KEY_FOR_GRACEFUL_TEST"},
        timeout=60,
    ).json()
    warn_keys_dummy = [w.get("key") for w in r_vlm_dummy.get("warnings", [])]
    vlm_err_msg = ((r_vlm_dummy.get("vlm") or {}).get("error_message") or {}).get("tr", "")
    ok &= check(
        "Mandatory #3b: 230x290 VLM Executed + Explicit Localized Error Message on Invalid Key",
        (r_vlm_dummy.get("vlm") or {}).get("enabled") is True
        and (r_vlm_dummy.get("vlm") or {}).get("used") is False
        and any(k in warn_keys_dummy for k in ("vlm_invalid_key", "vlm_unavailable"))
        and bool(vlm_err_msg)
        and bool(r_vlm_dummy.get("spectrum_png_base64")),
        f"vlm_err={(r_vlm_dummy.get('vlm') or {}).get('error_key')} msg={vlm_err_msg[:75]!r}",
    )

    # Direct verification of 230x290 VLM Success Override (including Gemini 2.5 Flash `thought` part parsing!)
    sys.path.insert(0, str(ROOT / "backend"))
    from unittest.mock import MagicMock, patch
    from analyzers import image_forensics as _img_mod

    fake_gemini_resp = MagicMock()
    fake_gemini_resp.status_code = 200
    fake_gemini_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "thought": True,
                            "text": "Thinking trace with braces {cat: true}: the 230x290 thumbnail shows an edited cat holding a shotgun.",
                        },
                        {
                            "text": json.dumps({
                                "scene_summary_tr": "Pompalı tüfek tutan kedi sahnesi (anlamsal olarak imkânsız meme/AI montajı).",
                                "scene_summary_en": "Cat holding a pump-action shotgun (semantically impossible meme/AI composite).",
                                "category": "manipulated_meme_or_composite",
                                "semantic_ai_probability": 94,
                                "anomalies": [
                                    {
                                        "tr": "Kedinin ön patileri tüfek kabzasını insan anatomisi gibi kavrıyor.",
                                        "en": "Cat's front paws grip the shotgun stock with human-like anatomy.",
                                    }
                                ],
                            })
                        },
                    ]
                }
            }
        ]
    }
    with patch("core.vlm_analyzer.requests.post", return_value=fake_gemini_resp) as mock_post:
        r_230_vlm_ok = _img_mod.analyze_image(
            build_low_res_thumbnail(230, 290),
            filename="cat_shotgun_230x290.jpg",
            mode="fast",
            enable_vlm=True,
            gemini_api_key="AIzaSyVALID_MOCKED_KEY_1234567890",
            lang="tr",
        )
        called_url = mock_post.call_args[0][0]
    ok &= check(
        "Mandatory #3c: 230x290 VLM Success -> Bypasses Low-Res Block, VLM Primary Authority & Likely AI Verdict",
        "gemini-2.5-flash:generateContent" in called_url
        and (r_230_vlm_ok.get("vlm") or {}).get("used") is True
        and r_230_vlm_ok.get("low_resolution") is True
        and r_230_vlm_ok.get("low_confidence") is False
        and r_230_vlm_ok.get("low_resolution_warning") is None
        and (r_230_vlm_ok.get("verdict") or {}).get("key") == "likely_ai"
        and (r_230_vlm_ok.get("ai_probability") or 0.0) >= 85.0,
        f"ai={r_230_vlm_ok.get('ai_probability')}% verdict={(r_230_vlm_ok.get('verdict') or {}).get('key')} "
        f"low_conf={r_230_vlm_ok.get('low_confidence')} model={(r_230_vlm_ok.get('vlm') or {}).get('model')}",
    )

    # ------------------------------------------------------------------
    # MANDATORY TEST 4: GitHub Forensics (`POST /analyze/github`)
    # ------------------------------------------------------------------
    t0 = time.time()
    r_gh = requests.post(
        f"{BASE}/analyze/github",
        json={
            "repo_url": "https://github.com/Aansatz/multimodal-ai-forensics",
            "mode": "max",
            "async_mode": False,
        },
        timeout=180,
    )
    if r_gh.status_code == 404:
        # Fallback to another small public repository if that repo is private/not yet pushed
        r_gh = requests.post(
            f"{BASE}/analyze/github",
            json={"repo_url": "https://github.com/kennethreitz/setup.py", "mode": "max", "async_mode": False},
            timeout=180,
        )
    gh_json = r_gh.json()
    cm = gh_json.get("commit_metrics") or {}
    ok &= check(
        "Mandatory #4: /analyze/github (Commit History + Code-Binoculars Forensics)",
        r_gh.status_code == 200
        and gh_json.get("ai_probability") is not None
        and cm.get("commits_fetched", 0) >= 1
        and isinstance(gh_json.get("signals"), list)
        and len(gh_json.get("signals", [])) >= 1,
        f"{time.time()-t0:.1f}s repo={(gh_json.get('repo') or {}).get('full_name')} "
        f"ai={gh_json.get('ai_probability')}% (code={gh_json.get('code_neural_score')}%, proc={gh_json.get('process_forensic_score')}%) "
        f"commits={cm.get('commits_fetched')} dumps={cm.get('single_shot_dumps')} files={len(gh_json.get('analyzed_files', []))}",
    )

    # ------------------------------------------------------------------
    # MANDATORY TEST 5: Video Smart Sharpest-Keyframe Selection (`POST /analyze/video`)
    # ------------------------------------------------------------------
    vid_bytes = build_synthetic_blur_vs_sharp_video()
    t0 = time.time()
    r_vid = requests.post(
        f"{BASE}/analyze/video",
        files={"file": ("blur_vs_sharp_test.mp4", vid_bytes, "video/mp4")},
        data={"mode": "fast", "async_mode": "false", "enable_vlm": "false"},
        timeout=120,
    ).json()
    sel_frames = r_vid.get("frames") or []
    sharp_scores = [fr.get("sharpness_score", 0.0) for fr in sel_frames]
    ok &= check(
        "Mandatory #5: /analyze/video Smart Sharpest-Keyframe Selection (rejects blurry & black frames)",
        r_vid.get("selection_method") == "sharpness_and_scene_diversity"
        and len(sel_frames) == 3
        and all(s > 200.0 for s in sharp_scores),
        f"{time.time()-t0:.1f}s candidates={(r_vid.get('video') or {}).get('candidate_frames_evaluated')} "
        f"selected_sharpness={sharp_scores} timestamps={[fr.get('timestamp_sec') for fr in sel_frames]}",
    )

    # Final RAM hygiene check
    h_end = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check(
        "Final RAM hygiene (`loaded_model is None`)",
        h_end.get("loaded_model") is None,
        f"avail_ram={h_end.get('ram_available_gb')}GB",
    )

    print("\nOVERALL:", "ALL MANDATORY VERIFICATION TESTS PASSED" if ok else "SOME TESTS FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
