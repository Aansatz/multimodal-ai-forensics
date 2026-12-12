# Multimodal AI Forensics — Local Server & Chrome Extension Edition

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Chrome Extension](https://img.shields.io/badge/Extension-Manifest%20V3-4285F4.svg)](https://developer.chrome.com/docs/extensions/mv3/)

**Multimodal AI Forensics** is a local-first, white-box AI detection and transparency suite designed to analyze **Documents & Text (including LaTeX/Overleaf), Images, Multi-Language Source Code, Audio, Video, and Live Screen Captures (OCR)** directly on your machine—with zero cloud uploads and zero API costs.

> **Repository Scope Notice:**  
> This repository contains the **Local Backend Server (FastAPI) + Chrome Extension (Manifest V3)** edition. All neural models and forensic pipelines run locally on `127.0.0.1:8000` for maximum privacy. The standalone / cloud-backed **Desktop & Mobile Application** edition will be developed and maintained in a separate repository.

---

## Why Local-First & White-Box?

Most commercial AI detectors are cloud-based black boxes that upload your unpublished papers, proprietary code, or private media to third-party servers and return a single unexplained percentage. **Multimodal AI Forensics** takes a different approach:

* **100% Local & Private:** Your files never leave your computer. Ideal for unpublished academic manuscripts, thesis drafts, competition reports, and proprietary codebases.
* **White-Box Forensic Evidence:** Instead of an opaque score, the system provides concrete mathematical and linguistic evidence—quoted page-numbered clues, section heatmaps, 2D FFT frequency spectra, Mel-Spectrograms, and line-by-line code surprisal heatmaps.
* **Calibrated Fusion Architecture:** In **Max Accuracy** mode, every modality prioritizes calibrated neural networks (**85% weight**) supported by forensic/stylometric analysis (**15% weight**), protected by short-input `low_confidence` guardrails.

---

## Core Modules & Capabilities

The Chrome Side Panel provides a bilingual (**TR | EN**) dark-mode interface with **Fast Mode** (quick probability estimate) and **Max Accuracy Mode** (deep neural + forensic analysis) across 6 tabs:

| Module | Supported Formats | Primary Neural Engine | Forensic & Visual Evidence |
| :--- | :--- | :--- | :--- |
| **📄 Document & Text** | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, **`.tex` (LaTeX / Overleaf)**, raw text | **Binoculars** (Cross-Perplexity) + **Fast-DetectGPT** Curvature (`Qwen2.5` Base/Instruct) & Multilingual AI-Text Classifier | **Quoted Forensic Evidence** (page-numbered AI polishing clues, human-authorship counter-evidence, style-shift diagnosis), section heatmap, XML metadata (Gamma/Canva/Tome), embedded image scanning |
| **🖼️ Image** | `.png`, `.jpg`, `.jpeg`, `.webp` | Pretrained **ViT / CLIP** AI-Image Classifier (resilient to JPEG/WhatsApp compression) | **2D Fast Fourier Transform (FFT)** high-frequency spectrum heatmap, **EXIF / PNG / C2PA** metadata & generator signature scanner |
| **💻 Multi-Language Code** | `.py`, `.cpp`, `.c`, `.js`, `.ts`, `.java`, `.cs`, `.go`, `.rs`, `.php`, `.rb`, `.html`, `.css`, `.sh`, `.sql`, etc. | **Code-Binoculars** (`Qwen2.5-Coder` Base/Instruct) + **Fast-DetectGPT** Curvature + Top-5 Token Hit Rate | **Line-by-Line Surprisal Heatmap**, Python **AST** analysis, universal stylometry (comment/docstring density, identifier entropy, `snake_case`/`camelCase` style-mixing) |
| **🎙️ Audio** | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` | **Deepfake-audio-detection-V2** (overlapping 4s windowed peak + mean aggregation) | **Mel-Spectrogram** heatmap, high-frequency cutoff ratio (8–12 kHz neural vocoder roll-off), spectral flatness, ZCR variance |
| **🎬 Video** | `.mp4`, `.mov`, `.webm`, `.mkv` | CPU-safe keyframe sampling (3–5 frames, downscaled to 512px) via Image Neural Engine + capped 15s Audio Deepfake Engine | Per-frame timestamp & probability breakdown, audio track summary, container metadata check (`Sora`, `Runway`, `Kling`, `Veo`, `Pika`, `Luma`, `HeyGen`, `C2PA`) |
| **✂️ Screenshot + OCR** | Live Chrome tab region capture | **RapidOCR (ONNX)** -> routed to Image Forensics or Text/Binoculars Engine | Drag-to-select region overlay, editable OCR text confirmation step before analysis |

---

## Forensic Evidence & Calibration Standards

### 1. Standardized Probability Bands
Rather than making binary claims, outputs are mapped to three calibrated bands:
* **`0% – 35%`**: Likely Human-Authored
* **`35% – 60%`**: Hybrid / AI-Assisted (Uncertain — e.g., human research with AI language polishing)
* **`60% – 100%`**: Likely AI-Generated

### 2. Quoted Academic & LaTeX Forensics
For `.pdf`, `.docx`, `.pptx`, and `.tex` (LaTeX/Overleaf) documents, the built-in **Forensic Evidence Engine** strips LaTeX syntax/math environments cleanly and distinguishes between full AI generation and legitimate AI language polishing by reporting:
* **AI & Polishing Clues:** Exact quotes with page numbers for high-frequency LLM academic phrasing.
* **Human-Authorship Counter-Evidence:** Natural keyboard typos, duplicate words, revision copy-paste artifacts, and manual bibliography formatting inconsistencies.
* **Style-Shift Diagnosis:** Compares Abstract/Conclusion scores against Body/Methodology sections to detect localized polishing.

### 3. Data Sufficiency Guardrails
If an input is too short to evaluate reliably (`< 60` words for text, `< 30` tokens for code, `< 2` seconds for audio), the backend explicitly returns a `low_confidence` warning instead of a misleading percentage.

---

## Project Architecture

```text
multimodal-ai-forensics/
├── backend/
│   ├── main.py                  # FastAPI server (127.0.0.1:8000) & REST endpoints
│   ├── core/
│   │   ├── model_manager.py     # Memory-safe lazy loader & sequential RAM/VRAM cleanup
│   │   ├── calibration.py       # Standardized probability mapping & guardrails
│   │   ├── forensic_evidence.py # Quoted AI/human clues & style-shift diagnosis
│   │   └── latex_cleaner.py     # Overleaf / .tex preprocessor
│   ├── analyzers/               # Text/Doc, Image, Code, Audio, Video, OCR engines
│   ├── requirements.txt         # Python dependencies
│   └── test_api.py              # Automated endpoint & calibration verification
├── extension/                   # Chrome Extension (Manifest V3 Side Panel)
│   ├── manifest.json
│   ├── sidepanel.html / .css
│   ├── app.js / api.js / render.js / i18n.js
│   ├── background.js / overlay.js
│   └── icons/
├── .gitignore
├── LICENSE
└── README.md