"""End-to-end calibration & verification suite for Multimodal AI Forensics v2.0."""
from __future__ import annotations

import base64
import io
import json
import pathlib
import re
import sys
import time

import docx
import numpy as np
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

BASE = "http://127.0.0.1:8000"
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"

# 1a. Clean, completely UNCOMMENTED AI-generated Python function (typical LLM LeetCode/DSA output)
AI_PYTHON_UNCOMMENTED = """from collections import deque
from typing import Dict, List, Optional, Tuple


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

# 1b. Clean, completely UNCOMMENTED AI-generated C++ function
AI_CPP_UNCOMMENTED = """#include <vector>
#include <queue>
#include <limits>
#include <utility>

std::vector<long long> dijkstraShortestPaths(
    int numVertices,
    const std::vector<std::vector<std::pair<int, int>>>& adjacencyList,
    int sourceVertex
) {
    const long long INF = std::numeric_limits<long long>::max();
    std::vector<long long> distances(numVertices, INF);
    distances[sourceVertex] = 0;

    using Node = std::pair<long long, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> minHeap;
    minHeap.emplace(0, sourceVertex);

    while (!minHeap.empty()) {
        auto [currentDist, currentVertex] = minHeap.top();
        minHeap.pop();
        if (currentDist > distances[currentVertex]) {
            continue;
        }
        for (const auto& [neighbor, weight] : adjacencyList[currentVertex]) {
            long long candidateDist = currentDist + weight;
            if (candidateDist < distances[neighbor]) {
                distances[neighbor] = candidateDist;
                minHeap.emplace(candidateDist, neighbor);
            }
        }
    }
    return distances;
}
"""

# 2a. Formal AI-style Turkish paragraph (>= 60 words)
TR_AI_PARAGRAPH = (
    "Günümüzde yapay zekâ teknolojileri, eğitimden sağlığa, finans sektöründen kamu yönetimine kadar "
    "pek çok alanda kapsamlı bir dönüşüm sürecini beraberinde getirmektedir. Büyük veri analitiği ve "
    "derin öğrenme algoritmalarının sunduğu olanaklar sayesinde kurumlar operasyonel verimliliklerini "
    "artırmakta ve karar alma mekanizmalarını çok daha hızlı bir şekilde optimize edebilmektedir. "
    "Bununla birlikte, söz konusu teknolojilerin sürdürülebilir ve güvenilir bir biçimde yaygınlaşabilmesi "
    "için veri gizliliği, algoritmik şeffaflık ve etik ilkelerin titizlikle göz önünde bulundurulması "
    "büyük önem taşımaktadır. Sonuç olarak, insan odaklı bir yaklaşım benimsenerek geliştirilen yapay "
    "zekâ sistemleri toplumsal faydayı en üst düzeye çıkarmada kritik bir rol oynamaktadır."
)

# 2b. Natural, idiosyncratic Turkish human paragraph (>= 60 words)
TR_HUMAN_PARAGRAPH = (
    "Sabah yedide çalar saati üç kere erteleyip sonunda yataktan fırladım ama kahve makinesinin fişini "
    "takmayı unutmuşum, yarım saat boş boş kupaya baktım resmen. Neyse ki durağa koşarken mahalledeki "
    "tekir kedi yine fırının önünde simit kırıntısı kovalıyordu da keyfim azıcık yerine geldi. Otobüste "
    "kulaklığın tek teki çalışmadı, yanımdaki amca da telefondan bağıra bağıra torununa tarla meselesini "
    "anlattı yol boyu. Akşam eve dönerken pazardan iki kilo mandalina kaptım, kabuğu biraz kalın çıktı "
    "fakat tadı ekşi-tatlı tam sevdiğim gibi; şimdi battaniyeyi çekip yarım kalan diziyi bitireceğim."
)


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
    ok &= check("Extension 5 Tabs present", tabs == ["text", "image", "code", "audio", "capture"], str(tabs))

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

    # 0. Health & Guardrails
    h0 = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check("GET /health", h0.get("status") == "ok", f"v{h0.get('version')} avail_ram={h0.get('ram_available_gb')}GB")

    short_code = requests.post(f"{BASE}/analyze/code", json={"code": "x = 1 + 2\nprint(x)", "mode": "fast"}, timeout=60).json()
    ok &= check("Guardrail: short code (<30 tokens)", short_code.get("low_confidence") is True)

    short_txt = requests.post(f"{BASE}/analyze/text", json={"text": "Kısa bir deneme cümlesi.", "mode": "fast"}, timeout=30).json()
    ok &= check("Guardrail: short text (<60 words)", short_txt.get("low_confidence") is True)

    # 1. MANDATORY TEST 1: /analyze/code in Max Accuracy Mode on clean uncommented AI Python & C++ (>= 70% AI)
    t0 = time.time()
    rc_py = requests.post(
        f"{BASE}/analyze/code",
        json={"code": AI_PYTHON_UNCOMMENTED, "mode": "max"},
        timeout=600,
    ).json()
    ok &= check(
        "Mandatory #1a: /analyze/code (Max, uncommented AI Python >= 70%)",
        (rc_py.get("ai_probability") or 0) >= 70.0 and len(rc_py.get("line_scores", [])) > 15,
        f"{time.time()-t0:.1f}s ai={rc_py.get('ai_probability')}% neural={rc_py.get('neural_score')}% "
        f"bino={rc_py.get('signals', {}).get('binoculars_ratio')} d={rc_py.get('signals', {}).get('fast_detectgpt_curvature_d')}",
    )

    t0 = time.time()
    rc_cpp = requests.post(
        f"{BASE}/analyze/code",
        json={"code": AI_CPP_UNCOMMENTED, "mode": "max"},
        timeout=600,
    ).json()
    ok &= check(
        "Mandatory #1b: /analyze/code (Max, uncommented AI C++ >= 70%)",
        (rc_cpp.get("ai_probability") or 0) >= 70.0 and rc_cpp.get("language") == "cpp",
        f"{time.time()-t0:.1f}s lang={rc_cpp.get('language')} ai={rc_cpp.get('ai_probability')}% "
        f"neural={rc_cpp.get('neural_score')}% bino={rc_cpp.get('signals', {}).get('binoculars_ratio')} "
        f"d={rc_cpp.get('signals', {}).get('fast_detectgpt_curvature_d')}",
    )

    # Verify strict memory cleanup after Max code analysis
    h_after_code = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check("RAM safety: models unloaded after /analyze/code", h_after_code.get("loaded_model") is None,
                f"avail_ram={h_after_code.get('ram_available_gb')}GB")

    # 2. MANDATORY TEST 2: /analyze/text in Max Accuracy Mode — Turkish AI vs natural Turkish Human
    t0 = time.time()
    rt_ai = requests.post(f"{BASE}/analyze/text", json={"text": TR_AI_PARAGRAPH, "mode": "max"}, timeout=600).json()
    rt_hu = requests.post(f"{BASE}/analyze/text", json={"text": TR_HUMAN_PARAGRAPH, "mode": "max"}, timeout=600).json()
    p_tr_ai = rt_ai.get("ai_probability") or 0.0
    p_tr_hu = rt_hu.get("ai_probability") or 100.0
    ok &= check(
        "Mandatory #2: /analyze/text (Max, Turkish AI vs Turkish Human clear separation)",
        p_tr_ai >= 60.0 and p_tr_hu < 45.0 and (p_tr_ai - p_tr_hu) >= 25.0,
        f"{time.time()-t0:.1f}s TR_AI={p_tr_ai}% (bino={rt_ai.get('signals',{}).get('binoculars_ratio')}, d={rt_ai.get('signals',{}).get('fast_detectgpt_curvature_d')}) "
        f"vs TR_HUMAN={p_tr_hu}% (bino={rt_hu.get('signals',{}).get('binoculars_ratio')}, d={rt_hu.get('signals',{}).get('fast_detectgpt_curvature_d')})",
    )

    # 3. MANDATORY TEST 3: /analyze/document with sample .pptx (with Gamma metadata + embedded image) AND .docx
    prs = Presentation()
    prs.core_properties.author = "Gamma App Presentation Engine"
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = "Yapay Zeka ve Dijital Dönüşüm Stratejisi"
    slide.placeholders[1].text = TR_AI_PARAGRAPH
    slide.notes_slide.notes_text_frame.text = "Sunum konuşmacı notu: operasyonel verimlilik vurgulanacaktır."

    emb_img = Image.effect_noise((256, 256), 50).convert("RGB")
    img_buf = io.BytesIO()
    emb_img.save(img_buf, format="PNG")
    img_buf.seek(0)
    slide.shapes.add_picture(img_buf, Inches(1), Inches(4), width=Inches(2))

    pptx_buf = io.BytesIO()
    prs.save(pptx_buf)
    rpptx = requests.post(
        f"{BASE}/analyze/document",
        files={"file": ("deck.pptx", pptx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.presentationml.presentation")},
        data={"mode": "fast", "async_mode": "false"},
        timeout=300,
    ).json()
    builders = [b["builder"] for b in rpptx.get("document", {}).get("ai_builder_signatures", [])]
    ok &= check(
        "Mandatory #3a: /analyze/document (.pptx + XML builder metadata + embedded image scan)",
        rpptx.get("document", {}).get("format") == "pptx"
        and "Gamma App" in builders
        and rpptx.get("embedded_images", {}).get("analyzed_count") == 1,
        f"ai={rpptx.get('ai_probability')}% builders={builders} embedded={rpptx.get('embedded_images', {}).get('analyzed_count')}",
    )

    d = docx.Document()
    d.add_heading("Project Report", level=1)
    d.add_paragraph(
        "Artificial intelligence has emerged as a pivotal force in modern enterprise software development. "
        "Furthermore, organizations are increasingly leveraging automated analytics pipelines to optimize "
        "decision-making processes and streamline complex cross-functional operations across global teams. "
        "Moreover, it is important to note that responsible governance frameworks play a crucial role in "
        "ensuring sustainable, ethical, and transparent deployment across diverse regulated industry verticals. "
        "In conclusion, continuous monitoring and structured evaluation remain essential pillars of long-term success."
    )
    docx_buf = io.BytesIO()
    d.save(docx_buf)
    rdocx = requests.post(
        f"{BASE}/analyze/document",
        files={"file": ("report.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        data={"mode": "fast", "async_mode": "false"},
        timeout=180,
    ).json()
    ok &= check(
        "Mandatory #3b: /analyze/document (.docx + English RoBERTa Fast Mode)",
        rdocx.get("document", {}).get("format") == "docx" and rdocx.get("ai_probability") is not None,
        f"ai={rdocx.get('ai_probability')}% engine={rdocx.get('models', {}).get('engine')}",
    )

    # 4. MANDATORY TEST 4: /analyze/audio with generated .wav + Mel-Spectrogram base64 PNG check
    sr = 24000
    t_arr = np.linspace(0, 3.2, int(sr * 3.2), endpoint=False, dtype=np.float32)
    # Band-limited harmonic signal (< 4 kHz) simulating narrowband vocoder output
    wav = (0.4 * np.sin(2 * np.pi * 220 * t_arr) + 0.2 * np.sin(2 * np.pi * 440 * t_arr) + 0.1 * np.sin(2 * np.pi * 880 * t_arr)).astype(np.float32)
    wav_buf = io.BytesIO()
    sf.write(wav_buf, wav, sr, format="WAV")
    raud = requests.post(
        f"{BASE}/analyze/audio",
        files={"file": ("test_clip.wav", wav_buf.getvalue(), "audio/wav")},
        data={"mode": "max", "async_mode": "false"},
        timeout=240,
    ).json()
    mel_png = Image.open(io.BytesIO(base64.b64decode(raud["mel_spectrogram_png_base64"])))
    ok &= check(
        "Mandatory #4: /analyze/audio (.wav + Mel-Spectrogram PNG + neural deepfake)",
        raud.get("low_confidence") is False and mel_png.width > 300 and raud.get("ai_probability") is not None,
        f"ai={raud.get('ai_probability')}% neural={raud.get('neural_score')}% mel_size={mel_png.size} hf_pct={raud.get('acoustic',{}).get('hf_cutoff_percent')}%",
    )

    # 5. Image Forensics Max Mode (Swin/ViT ensemble) & OCR check
    ri = requests.post(
        f"{BASE}/analyze/image",
        files={"file": ("img.png", img_buf.getvalue(), "image/png")},
        data={"mode": "max", "async_mode": "false"},
        timeout=180,
    ).json()
    ok &= check(
        "Image Forensics (Max Mode Swin/ViT Ensemble + 2D FFT)",
        len(ri.get("models", [])) == 2 and bool(ri.get("spectrum_png_base64")),
        f"ai={ri.get('ai_probability')}% models={[m['model'].split('/')[-1] for m in ri.get('models', [])]}",
    )

    ocr_im = Image.new("RGB", (900, 140), "white")
    dr = ImageDraw.Draw(ocr_im)
    try:
        fnt = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        fnt = ImageFont.load_default()
    dr.text((20, 45), "Görselden okunan Türkçe OCR testi.", fill="black", font=fnt)
    ob = io.BytesIO()
    ocr_im.save(ob, format="PNG")
    rocr = requests.post(f"{BASE}/ocr", files={"file": ("ocr.png", ob.getvalue(), "image/png")}, timeout=60).json()
    ok &= check("POST /ocr (RapidOCR intact)", "Türkçe" in rocr.get("text", ""), f"text={rocr.get('text')!r}")

    h_end = requests.get(f"{BASE}/health", timeout=10).json()
    ok &= check("Final RAM hygiene check", h_end.get("loaded_model") is None,
                f"avail_ram={h_end.get('ram_available_gb')}GB")

    print("\nOVERALL:", "ALL MANDATORY CALIBRATION TESTS PASSED" if ok else "SOME TESTS FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
