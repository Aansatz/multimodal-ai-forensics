# Multimodal AI Forensics — Local Server & Browser Extension Edition

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Browser Extension](https://img.shields.io/badge/Extension-Manifest%20V3%20(Chromium)-4285F4.svg)](https://developer.chrome.com/docs/extensions/mv3/)

> 🌐 **Language / Dil:** [🇬🇧 English](#english) | [🇹🇷 Türkçe](#türkçe)

---

<a id="english"></a>
## 🇬🇧 English

**Multimodal AI Forensics** is a local-first, white-box AI detection and transparency suite designed to analyze **Documents & Text (including LaTeX/Overleaf), Images, Multi-Language Source Code, Audio, Video, and Live Screen Captures (OCR)** directly on your machine—with zero cloud uploads and zero API costs.

> **Repository Scope Notice:**  
> This repository contains the **Local Backend Server (FastAPI) + Chromium Browser Extension (Manifest V3)** edition (compatible with **Google Chrome, Microsoft Edge, Brave, Opera, Vivaldi, and Arc**). All neural models and forensic pipelines run locally on `127.0.0.1:8000` for maximum privacy. The standalone / cloud-backed **Web (PWA), Desktop & Mobile Application** edition (which will also support Safari & iOS) will be developed and maintained in a separate repository.

### Why Local-First & White-Box?
* **100% Local & Private:** Your files never leave your computer. Ideal for unpublished academic papers, thesis drafts, competition reports, and proprietary codebases.
* **White-Box Forensic Evidence:** Instead of an opaque percentage, the system reports concrete mathematical and linguistic clues—quoted page-numbered AI/human evidence, section heatmaps, 2D FFT frequency spectra, Mel-Spectrograms, and line-by-line code surprisal heatmaps.
* **Calibrated Fusion & Guardrails:** In **Max Accuracy** mode, every modality prioritizes calibrated neural networks (**85% weight**) supported by forensic/stylometric analysis (**15% weight**), protected by short-input, noisy-OCR, and **Digital Screenshot / UI** guardrails.

### Core Modules & Capabilities

| Module | Supported Formats | Primary Neural Engine | Forensic & Visual Evidence |
| :--- | :--- | :--- | :--- |
| **📄 Document & Text** | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, **`.tex` (LaTeX / Overleaf)**, raw text | **Binoculars** + **Fast-DetectGPT** (`Qwen2.5` Base/Instruct) + Markdown/LaTeX Preprocessor | Quoted page-numbered AI polishing clues, human-authorship counter-evidence, style-shift diagnosis, XML metadata (Gamma/Canva/Tome), embedded image scanning |
| **🖼️ Image** | `.png`, `.jpg`, `.jpeg`, `.webp` | Pretrained **ViT / CLIP** Ensemble + **Opt-in Hybrid Gemini VLM Semantic Layer** | **2D FFT** spectrum, **JPEG ELA** splicing analysis, auto letterbox cropping, `<300px` low-res & **UI Screenshot** false-positive guardrails, **EXIF / PNG / C2PA** |
| **💻 Multi-Language Code & GitHub** | `.py`, `.cpp`, `.c`, `.js`, `.ts`, `.java`, `.cs`, `.go`, `.rs`, `.php`, `.rb`, `.html`, `.css`, `.sh`, `.sql` + **GitHub Repo URL** | **Code-Binoculars** (`Qwen2.5-Coder` Base/Instruct) + **Fast-DetectGPT** + **GitHub Commit Forensics** | Line-by-line surprisal heatmap, AST & stylometry, plus **GitHub commit anomalies** (single-shot dumps, commit velocity, refactoring deficit) |
| **🎙️ Audio** | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` | **Deepfake-audio-detection-V2** (4s overlapping windows, peak + mean) | **Mel-Spectrogram** heatmap, high-frequency cutoff ratio (8–12 kHz vocoder roll-off), spectral flatness, ZCR variance |
| **🎬 Video** | `.mp4`, `.mov`, `.webm`, `.mkv` | **Smart 18-Candidate Sharpest-Keyframe Selector** (Laplacian + scene diversity) + opt-in VLM + 15s Audio Deepfake | Per-frame sharpness, timestamp & probability breakdown, audio summary, container metadata (`Sora`, `Runway`, `Kling`, `Veo`, `Pika`, `Luma`, `HeyGen`, `C2PA`) |
| **✂️ Screenshot + OCR** | Live browser tab / paused video region capture | **RapidOCR (ONNX)** + VLM-capable video-frame screenshot forensics | Drag-to-select overlay, editable OCR confirmation step, **1-Click HTML / Printable PDF Forensic Report Export** across all tabs |

### Hardware-Aware Architecture & Calibration
* **Native CPU `torch.float32` Rule:** Never uses `bfloat16` on CPU (which causes 10–20× slower emulation); always runs native AVX2 `torch.float32` on CPU and automatically switches to `bfloat16` / `float16` only when a CUDA GPU is available.
* **Single-Slot Memory Manager (`backend/core/model_manager.py`):** Never holds multiple heavy neural models in RAM simultaneously; executes `del model; gc.collect()` after each stage to stay safe on 8 GB+ machines.
* **Calibrated Verdict Bands:**
  * `0–35%`: Likely Human
  * `35–60%`: Hybrid or AI-Assisted (Uncertain)
  * `60–100%`: Likely AI-Generated

### Quick Start
```bash
git clone [https://github.com/Aansatz/multimodal-ai-forensics.git](https://github.com/Aansatz/multimodal-ai-forensics.git)
cd multimodal-ai-forensics/backend
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```
Then open your Chromium-based browser's extensions page (**Chrome:** `chrome://extensions`, **Edge:** `edge://extensions`, **Brave:** `brave://extensions`, **Opera:** `opera://extensions`) -> enable **Developer mode** -> click **Load unpacked** -> select the `extension/` folder.

### Disclaimer
AI detection is probabilistic, not definitive proof of authorship. Results should always be used as **decision-support evidence** alongside human review.

---

<a id="türkçe"></a>
## 🇹🇷 Türkçe

**Multimodal AI Forensics**, **Belge & Metin (LaTeX/Overleaf dahil), Görsel, Çok Dilli Kaynak Kod, Ses, Video ve Canlı Ekran Görüntüsü (OCR)** analizlerini buluta hiçbir veri yüklemeden, sıfır API maliyetiyle doğrudan kendi bilgisayarınızda çalıştıran yerel-öncelikli ve şeffaf (white-box) bir yapay zekâ adli analiz aracıdır.

> **Depo Kapsamı Notu:**  
> Bu depo, projenin **Yerel Sunucu (FastAPI) + Chromium Tarayıcı Eklentisi (Manifest V3)** sürümünü içerir (**Google Chrome, Microsoft Edge, Brave, Opera, Vivaldi ve Arc** ile uyumludur). Tüm sinir ağları ve adli analiz katmanları maksimum gizlilik için yerelde `127.0.0.1:8000` adresinde çalışır. Bağımsız / bulut destekli **Web (PWA), Masaüstü ve Mobil Uygulama** sürümü (Safari ve iOS destekli) ayrı bir depoda geliştirilecektir.

### Neden Yerel-Öncelikli ve Şeffaf (White-Box)?
* **%100 Yerel ve Gizli:** Dosyalarınız bilgisayarınızdan dışarı çıkmaz. Henüz yayınlanmamış akademik makaleler, tez taslakları, yarışma raporları ve özel kod tabanları için idealdir.
* **Şeffaf Adli Kanıtlar:** Tek bir kapalı yüzde vermek yerine somut matematiksel ve dilsel kanıtlar sunar: sayfa numaralı alıntılı AI/insan izleri, bölüm ısı haritaları, 2B FFT frekans spektrumları, Mel-Spektrogramlar ve satır bazlı kod şaşkınlık haritaları.
* **Kalibre Füzyon ve Kalkanlar:** **Maksimum Doğruluk** modunda tüm modüller kalibre sinir ağlarını (**%85 ağırlık**) adli/stilometrik analizle (**%15 ağırlık**) birleştirir; kısa girdi, bozuk OCR ve **Dijital Ekran Görüntüsü / Arayüz (UI)** yanlış pozitif kalkanlarıyla korunur.

### Temel Modüller ve Yetenekler

| Modül | Desteklenen Formatlar | Ana Sinir Ağı Motoru | Adli ve Görsel Kanıtlar |
| :--- | :--- | :--- | :--- |
| **📄 Belge & Metin** | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, **`.tex` (LaTeX / Overleaf)**, ham metin | **Binoculars** + **Fast-DetectGPT** (`Qwen2.5` Base/Instruct) + Markdown/LaTeX Temizleyici | Sayfa numaralı alıntılı AI dil düzeltmesi izleri, insan yazımı karşı-kanıtları, stil kırılması teşhisi, XML metaverisi (Gamma/Canva/Tome), gömülü görsel taraması |
| **🖼️ Görsel** | `.png`, `.jpg`, `.jpeg`, `.webp` | Önceden eğitilmiş **ViT / CLIP** + **İsteğe Bağlı Hibrit Gemini VLM Anlamsal Analizi** | **2B FFT** spektrumu, **JPEG ELA** montaj analizi, otomatik letterbox kırpma, `<300px` düşük çözünürlük ve **UI Ekran Görüntüsü** kalkanları, **EXIF / C2PA** |
| **💻 Çok Dilli Kod & GitHub** | `.py`, `.cpp`, `.c`, `.js`, `.ts`, `.java`, `.cs`, `.go`, `.rs`, `.php`, `.rb`, `.html`, `.css`, `.sh`, `.sql` + **GitHub Depo URL** | **Code-Binoculars** (`Qwen2.5-Coder` Base/Instruct) + **Fast-DetectGPT** + **GitHub Commit Adli Analizi** | Satır bazlı şaşkınlık ısı haritası, Python **AST** & stilometri + **GitHub commit anomalileri** (tek seferde kod yığını, hız, silme/ekleme oranı) |
| **🎙️ Ses** | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` | **Deepfake-audio-detection-V2** (4 sn örtüşen pencereler, tepe + ortalama) | **Mel-Spektrogram** ısı haritası, yüksek frekans kesim oranı (8–12 kHz vocoder izi), spektral düzlük, ZCR varyansı |
| **🎬 Video** | `.mp4`, `.mov`, `.webm`, `.mkv` | **Akıllı 18-Aday En Net Kare Seçici** (Laplacian keskinlik + sahne çeşitliliği) + isteğe bağlı VLM + 15 sn Ses Deepfake | Kare bazlı keskinlik, zaman damgası ve olasılık dökümü, ses özeti, kapsayıcı metaveri taraması (`Sora`, `Runway`, `Kling`, `Veo`, `Pika`, `Luma`, `HeyGen`, `C2PA`) |
| **✂️ Ekran + OCR** | Canlı sekme / duraklatılmış video karesi yakalama | **RapidOCR (ONNX)** + VLM destekli video ekran görüntüsü analizi | Sürükle-seç ekran katmanı, düzenlenebilir OCR onay adımı ve tüm sekmelerde **Tek Tıkla HTML / PDF Adli Rapor İndirme** |

### Donanım Dostu Mimari ve Kalibrasyon
* **CPU `torch.float32` Hız Kuralı:** CPU üzerinde 10–20× yavaş emülasyona yol açan `bfloat16` asla kullanılmaz; CPU'da daima yerel AVX2 `torch.float32`, yalnızca CUDA GPU varsa `bfloat16` / `float16` seçilir.
* **Tek-Slot Bellek Yöneticisi (`backend/core/model_manager.py`):** Aynı anda birden fazla ağır model RAM'de tutulmaz; her aşama sonrasında `del model; gc.collect()` çalıştırılarak 8 GB+ RAM'li makinelerde güvenli çalışır.
* **Standart Karar Bantları:**
  * `0–35%`: İnsan Üretimi
  * `35–60%`: Hibrit veya AI Destekli (Belirsiz)
  * `60–100%`: Yüksek AI Olasılığı

### Hızlı Kurulum
```bash
git clone [https://github.com/Aansatz/multimodal-ai-forensics.git](https://github.com/Aansatz/multimodal-ai-forensics.git)
cd multimodal-ai-forensics/backend
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```
Ardından Chromium tabanlı tarayıcınızın uzantılar sayfasını açın (**Chrome:** `chrome://extensions`, **Edge:** `edge://extensions`, **Brave:** `brave://extensions`, **Opera:** `opera://extensions`) -> **Geliştirici modu**nu etkinleştirin -> **Paketlenmemiş öğe yükle** diyerek `extension/` klasörünü seçin.

### Sorumluluk Reddi
Yapay zekâ tespiti olasılıksaldır, kesin yazarlık kanıtı değildir. Sonuçlar her zaman insan incelemesiyle birlikte **karar destek kanıtı** olarak kullanılmalıdır.

---

## License / Lisans

Licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.