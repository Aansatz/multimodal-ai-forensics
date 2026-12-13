"""End-to-end calibration, guardrail, and real-world verification suite for Multimodal AI Forensics."""
from __future__ import annotations

import base64
import io
import json
import pathlib
import re
import sys
import time

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:8000"
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"

AI_PYTHON_UNCOMMENTED = """from collections import deque
from typing import Dict, List, Tuple


def shortest_path_with_obstacles(
    grid: List[List[int]],
    max_eliminations: int,
) -> int:
    rows = len(grid)
    cols = len(grid[0])
    if rows == 1 and cols == 1:
        return 0
    if max_eliminations >= rows + cols - 2:
        return rows + cols - 2

    queue = deque([(0, 0, max_eliminations, 0)])
    visited: Dict[Tuple[int, int], int] = {(0, 0): max_eliminations}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    while queue:
        current_row, current_col, remaining, steps = queue.popleft()
        for delta_row, delta_col in directions:
            next_row = current_row + delta_row
            next_col = current_col + delta_col
            if 0 <= next_row < rows and 0 <= next_col < cols:
                next_remaining = remaining - grid[next_row][next_col]
                if next_remaining < 0:
                    continue
                if next_row == rows - 1 and next_col == cols - 1:
                    return steps + 1
                state = (next_row, next_col)
                if state not in visited or visited[state] < next_remaining:
                    visited[state] = next_remaining
                    queue.append((next_row, next_col, next_remaining, steps + 1))
    return -1
"""

EN_HUMAN_PARAGRAPH = (
    "I spent most of Tuesday afternoon chasing a stupid off-by-one bug in our deployment script that only "
    "triggered when someone pushed a branch name with two hyphens in it. At first I blamed the runner cache "
    "and wasted forty minutes wiping temp folders on the build box—total dead end. Turns out my old awk "
    "one-liner from 2022 split on dashes instead of slashes, and nobody noticed until Maria tagged a hotfix "
    "for the billing modal before lunch. Anyway, I swapped the whole mess for three lines of Python, grabbed "
    "a cold tea from the kitchen, and swore I'd never touch shell regexes after midnight again."
)

TR_AI_PARAGRAPH = (
    "Modern kurumsal yazılım mimarilerinde yerel öncelikli yapay zekâ çözümleri, veri mahremiyeti ve düşük "
    "gecikme süresi açısından kritik avantajlar sunmaktadır. Bulut tabanlı kapalı kutu servislerin aksine, "
    "açıklanabilir adli analiz yaklaşımları hem istatistiksel dil modeli sinyallerini hem de metin içi somut "
    "kanıtları şeffaf biçimde bir araya getirir. Bununla birlikte, söz konusu sistemlerin güvenilir biçimde "
    "yaygınlaşabilmesi için algoritmik şeffaflık ve kalibrasyon standartlarının titizlikle göz önünde "
    "bulundurulması büyük önem taşımaktadır. Sonuç olarak karar vericiler, tek bir olasılık yüzdesine bağlı "
    "kalmadan belgenin yapısal bütünlüğünü ve olası dil düzeltmesi katmanlarını güvenle değerlendirebilir."
)

TR_HUMAN_PARAGRAPH = (
    "Sabah yedide çalar saati üç kere erteleyip sonunda yataktan fırladım ama kahve makinesinin fişini "
    "takmayı unutmuşum, yarım saat boş boş kupaya baktım resmen. Neyse ki durağa koşarken mahalledeki "
    "tekir kedi yine fırının önünde simit kırıntısı kovalıyordu da keyfim azıcık yerine geldi. Otobüste "
    "kulaklığın tek teki çalışmadı, yanımdaki amca da telefondan bağıra bağıra torununa tarla meselesini "
    "anlattı yol boyu. Akşam eve dönerken pazardan iki kilo mandalina kaptım, kabuğu biraz kalın çıktı "
    "fakat tadı ekşi-tatlı tam sevdiğim gibi; şimdi battaniyeyi çekip yarım kalan diziyi bitireceğim."
)

NOISY_TABLE_OCR_TEXT = """三  Repository Files  |  Type  |  Size  |  Updated
backend/main.py  |  .py  |  14.2 KB  |  2m ago
backend/core/model_manager.py  |  .py  |  19.8 KB  |  5m ago
extension/render.js  |  .js  |  21.4 KB  |  1m ago
samples/demo_clip.mp4  |  .mp4  |  4.1 MB  |  yesterday
weights/detector.safetensors  |  .safetensors  |  三  |  cached
"""


def extract_readme_english_prose() -> str:
    """Extract the English prose paragraphs from README.md ('Why Local-First & White-Box?', 'Forensic Evidence', 'Disclaimer')."""
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    target_paragraphs = []
    for block in md.split("\n\n"):
        s = block.strip()
        if not s or s.startswith(("#", "|", "```", "---", "-", "1.", "2.", "3.", "*(")):
            continue
        if s.startswith("**["):
            continue
        # Select English prose paragraphs (no Turkish-specific diacritics)
        if not re.search(r"[çğıöşüÇĞİÖŞÜ]", s) and len(s.split()) >= 20:
            target_paragraphs.append(s)
    return "\n\n".join(target_paragraphs)


def build_dark_ui_table_screenshot() -> bytes:
    """Generate a realistic dark-mode GitHub/IDE table UI screenshot with crisp gridlines, solid theme surfaces, and a stray `三` menu icon."""
    w, h = 960, 540
    im = Image.new("RGB", (w, h), (13, 17, 23))  # #0d1117 GitHub dark canvas
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("consola.ttf", 18)
        font_bold = ImageFont.truetype("arialbd.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        font_bold = font

    # Top navbar (#161b22) + border (#30363d)
    dr.rectangle([0, 0, w, 54], fill=(22, 27, 34))
    dr.line([0, 54, w, 54], fill=(48, 54, 61), width=2)
    dr.text((22, 16), "三   ai-forensics-local / backend / analyzers", fill=(230, 237, 243), font=font_bold)

    # Table container (#161b22 header + crisp #30363d gridlines)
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
        ("text_forensics.py", ".py", "Calibrated", "4.2 s"),
        ("image_forensics.py", ".py", "UI Guardrail", "1.4 s"),
        ("video_forensics.py", ".mp4", "CPU Safe", "11.8 s"),
        ("audio_forensics.py", ".wav", "16 kHz Mono", "3.1 s"),
        ("render.js", ".js", "Bilingual", "0.1 s"),
        ("sidepanel.css", ".css", "Dark Theme", "0.1 s"),
    ]
    row_h = 56
    for ri, row in enumerate(rows):
        ry = ty0 + 44 + ri * row_h
        if ri > 0:
            dr.line([tx0, ry, tx1, ry], fill=(48, 54, 61), width=1)
        for ci, cell in enumerate(row):
            color = (88, 166, 255) if ci == 0 else (201, 209, 217)
            dr.text((cols[ci] + 16, ry + 17), cell, fill=color, font=font)

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def check(name: str, ok: bool, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" -> {detail}" if detail else ""), flush=True)
    return bool(ok)


def verify_extension() -> bool:
    ok = True
    manifest = json.loads((EXT / "manifest.json").read_text(encoding="utf-8"))
    ok &= check("Extension Manifest V3", manifest.get("manifest_version") == 3)

    html = (EXT / "sidepanel.html").read_text(encoding="utf-8")
    tabs = re.findall(r'class="tab[^"]*"\s+data-tab="([^"]+)"', html)
    ok &= check("Extension 6 Tabs present", tabs == ["text", "image", "code", "audio", "video", "capture"], str(tabs))

    i18n_src = (EXT / "i18n.js").read_text(encoding="utf-8")
    strip_c = lambda s: re.sub(r"^\s*//.*$", "", s, flags=re.MULTILINE)
    tr_b = strip_c(i18n_src.split("tr: {")[1].split("\n  },\n  en: {")[0])
    en_b = strip_c(i18n_src.split("\n  },\n  en: {")[1].split("\n  },\n};")[0])
    key_re = re.compile(r"(?:^\s*|,\s*)([A-Za-z][A-Za-z0-9_]*)\s*:\s*\"", re.MULTILINE)
    tr_keys, en_keys = set(key_re.findall(tr_b)), set(key_re.findall(en_b))
    ok &= check("Extension TR/EN i18n parity", tr_keys == en_keys, f"{len(tr_keys)} keys")

    used = set(re.findall(r'data-i18n(?:-(?:html|title|placeholder))?="([^"]+)"', html))
    for jsf in ("app.js", "render.js", "api.js"):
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
    ok = verify_extension()

    h0 = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check("GET /health", h0.get("status") == "ok", f"v{h0.get('version')} avail_ram={h0.get('ram_available_gb')}GB")

    # ------------------------------------------------------------------
    # MANDATORY VERIFICATION 1: Self-Test on README.md prose (>= 65% AI) + EN Human control (< 35%)
    # ------------------------------------------------------------------
    readme_prose = extract_readme_english_prose()
    t0 = time.time()
    r_readme = requests.post(
        f"{BASE}/analyze/text",
        json={"text": readme_prose, "mode": "max"},
        timeout=180,
    ).json()
    readme_ai = r_readme.get("ai_probability") or 0.0
    ok &= check(
        "Mandatory #1a: Self-Test on README.md prose (Max Mode >= 65% AI)",
        readme_ai >= 65.0 and r_readme.get("low_confidence") is False,
        f"{time.time()-t0:.1f}s ai={readme_ai}% neural={r_readme.get('neural_score')}% "
        f"bino={r_readme.get('signals',{}).get('binoculars_ratio')} "
        f"d100={r_readme.get('signals',{}).get('fast_detectgpt_curvature_d')} "
        f"po={r_readme.get('signals',{}).get('rlhf_nll_ratio')}",
    )

    # Also verify raw README.md WITH Markdown headings/bold/dividers strips cleanly and still scores >= 65% AI
    raw_readme_sections = (
        "## 🛡️ Why Local-First & White-Box?\n\n"
        + readme_prose.replace("\n\n", "\n\n---\n\n### 🔬 Section\n\n")
    )
    r_md = requests.post(
        f"{BASE}/analyze/text",
        json={"text": raw_readme_sections, "mode": "max"},
        timeout=180,
    ).json()
    ok &= check(
        "Mandatory #1b: Raw Markdown README sections stripped & scored (>= 65% AI)",
        (r_md.get("ai_probability") or 0.0) >= 65.0 and r_md.get("text_quality", {}).get("markdown_cleaned") is True,
        f"ai={r_md.get('ai_probability')}% md_cleaned={r_md.get('text_quality', {}).get('markdown_cleaned')}",
    )

    r_en_hum = requests.post(
        f"{BASE}/analyze/text",
        json={"text": EN_HUMAN_PARAGRAPH, "mode": "max"},
        timeout=180,
    ).json()
    ok &= check(
        "Mandatory #1c: English Human control (< 35% Likely Human)",
        (r_en_hum.get("ai_probability") or 100.0) < 35.0,
        f"ai={r_en_hum.get('ai_probability')}% neural={r_en_hum.get('neural_score')}%",
    )

    # ------------------------------------------------------------------
    # MANDATORY VERIFICATION 2: Turkish AI vs. Natural Turkish Human separation
    # ------------------------------------------------------------------
    t0 = time.time()
    rt_ai = requests.post(f"{BASE}/analyze/text", json={"text": TR_AI_PARAGRAPH, "mode": "max"}, timeout=180).json()
    rt_hu = requests.post(f"{BASE}/analyze/text", json={"text": TR_HUMAN_PARAGRAPH, "mode": "max"}, timeout=180).json()
    p_tr_ai = rt_ai.get("ai_probability") or 0.0
    p_tr_hu = rt_hu.get("ai_probability") or 100.0
    ok &= check(
        "Mandatory #2: Turkish AI vs. Turkish Human clear separation (Max Mode)",
        p_tr_ai >= 65.0 and p_tr_hu < 35.0 and (p_tr_ai - p_tr_hu) >= 35.0,
        f"{time.time()-t0:.1f}s TR_AI={p_tr_ai}% (neural={rt_ai.get('neural_score')}%) "
        f"vs TR_HUMAN={p_tr_hu}% (neural={rt_hu.get('neural_score')}%)",
    )

    # ------------------------------------------------------------------
    # MANDATORY VERIFICATION 3: Dark-Mode UI/Table Screenshot Guardrail
    # ------------------------------------------------------------------
    ui_png = build_dark_ui_table_screenshot()
    t0 = time.time()
    r_ui = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("github_dark_table.png", ui_png, "image/png")},
        data={"mode": "max", "async_mode": "false"},
        timeout=120,
    ).json()
    ok &= check(
        "Mandatory #3a: Dark-Mode UI/Table Screenshot Guardrail (`is_screenshot_or_ui: true`)",
        r_ui.get("is_screenshot_or_ui") is True
        and r_ui.get("low_confidence") is True
        and r_ui.get("verdict", {}).get("key") != "likely_ai"
        and bool(r_ui.get("screenshot_warning", {}).get("tr")),
        f"{time.time()-t0:.1f}s is_ui={r_ui.get('is_screenshot_or_ui')} verdict={r_ui.get('verdict', {}).get('key')} "
        f"dampened_signal={r_ui.get('ai_signal_score')}% raw_neural={r_ui.get('raw_neural_score')}% "
        f"flat={r_ui.get('ui_forensics', {}).get('flat_pixel_ratio')}",
    )

    # Control: Non-UI synthetic noise/texture image does NOT trigger UI screenshot detector
    non_ui_buf = io.BytesIO()
    Image.effect_noise((320, 320), 65).convert("RGB").save(non_ui_buf, format="JPEG", quality=90)
    r_non_ui = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("photo_texture.jpg", non_ui_buf.getvalue(), "image/jpeg")},
        data={"mode": "fast", "async_mode": "false"},
        timeout=120,
    ).json()
    ok &= check(
        "Mandatory #3b: Non-UI image control (`is_screenshot_or_ui: false`)",
        r_non_ui.get("is_screenshot_or_ui") is False,
        f"is_ui={r_non_ui.get('is_screenshot_or_ui')} ai={r_non_ui.get('ai_probability')}%",
    )

    # ------------------------------------------------------------------
    # MANDATORY VERIFICATION 4: Noisy Table / File-List / OCR Guardrail + RapidOCR CJK Filter
    # ------------------------------------------------------------------
    r_noisy = requests.post(
        f"{BASE}/analyze/text",
        json={"text": NOISY_TABLE_OCR_TEXT, "mode": "max"},
        timeout=60,
    ).json()
    warn_tr = (r_noisy.get("input_warning") or {}).get("tr", "")
    warn_en = (r_noisy.get("input_warning") or {}).get("en", "")
    ok &= check(
        "Mandatory #4a: Fragmented Table / Extension / Noisy OCR Text -> `low_confidence: true`",
        r_noisy.get("low_confidence") is True
        and r_noisy.get("is_fragmented_or_noisy") is True
        and r_noisy.get("ai_probability") is None
        and "Tablo, dosya listesi veya bozuk OCR metni" in warn_tr
        and "Table, file list, or noisy OCR text" in warn_en,
        f"low_conf={r_noisy.get('low_confidence')} reasons={r_noisy.get('text_quality', {}).get('reasons')}",
    )

    r_ocr = requests.post(
        f"{BASE}/ocr",
        files={"file": ("github_dark_table.png", ui_png, "image/png")},
        timeout=60,
    ).json()
    ok &= check(
        "Mandatory #4b: /ocr reading-order clustering, CJK `三` stripping & table warning",
        "三" not in r_ocr.get("text", "")
        and "text_forensics.py" in r_ocr.get("text", "")
        and r_ocr.get("is_table_like") is True
        and bool((r_ocr.get("ocr_quality_warning") or {}).get("tr")),
        f"lines={r_ocr.get('lines')} removed_noise={r_ocr.get('removed_noise_tokens')} is_table={r_ocr.get('is_table_like')}",
    )

    # Regression check: Code Forensics still >= 70% on uncommented AI Python & RAM freed
    rc_py = requests.post(
        f"{BASE}/analyze/code",
        json={"code": AI_PYTHON_UNCOMMENTED, "mode": "max"},
        timeout=180,
    ).json()
    ok &= check(
        "Regression: /analyze/code (Max, uncommented AI Python >= 70%)",
        (rc_py.get("ai_probability") or 0.0) >= 70.0,
        f"ai={rc_py.get('ai_probability')}% neural={rc_py.get('neural_score')}%",
    )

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
