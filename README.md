# 🛡️ Multimodal AI Forensics & Transparency Suite (v2.1)

![Version](https://img.shields.io/badge/version-2.1.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Local--First-009688?logo=fastapi&logoColor=white)
![Chrome Extension](https://img.shields.io/badge/Chrome-Manifest%20V3-4285F4?logo=googlechrome&logoColor=white)
![Languages](https://img.shields.io/badge/UI%20%26%20Reports-TR%20%7C%20EN-orange)

[🇹🇷 Türkçe Dokümantasyon](#-türkçe) | [🇬🇧 English Documentation](#-english)

---

## 🇹🇷 Türkçe

**Multimodal AI Forensics & Transparency Suite**, metinler, akademik belgeler, sunumlar, LaTeX/Overleaf taslakları, görseller, videolar, ses kayıtları ve kaynak kodlar için geliştirilmiş **yerel-öncelikli (Local-First)** ve **açıklanabilir (White-Box)** bir yapay zekâ adli analiz platformudur.

Kapalı kutu (black-box) dedektörlerin aksine yalnızca tek bir yüzde vermekle kalmaz; **sinir ağı olasılık geometrisi (%85)** ile **adli bilişim / stilometri sinyallerini (%15)** birleştirerek alıntılı, sayfa numaralı, spektral grafikli ve yazdırılabilir **PDF adli raporlar** üretir.

### 📊 Analiz Modülleri ve Motor Mimarisi

| Modül | Desteklenen Formatlar | ⚡ Hızlı Mod (Fast) | 🎯 Maksimum Doğruluk Modu (Max Accuracy) | 🔬 Adli Kanıt & Görselleştirme Katmanı |
| :--- | :--- | :--- | :--- | :--- |
| **📄 Metin, Belge & LaTeX** | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, `.tex` (Overleaf) | Çok dilli hafif AI-metin sınıflandırıcısı + Burstiness | **Qwen2.5** (Base + Instruct) Kayan Pencere **Binoculars** + **Fast-DetectGPT** eğriliği + Stilometri | Bölüm bazlı ısı haritası, sayfa numaralı AI/İnsan alıntıları, Stil Kırılması (Style-Shift) teşhisi, gömülü görsel taraması, XML metadata (Gamma/Canva/Tome) |
| **🖼️ Görsel Adli Analizi** | `.png`, `.jpg`, `.jpeg`, `.webp`, Ekran Görüntüsü | EXIF / PNG / C2PA metadata + JPEG ELA + 2B FFT | Önceden eğitilmiş **ViT / CLIP** AI-Görsel Sınıflandırıcısı + **Hibrit Gemini VLM** (`gemini-2.5-flash` / `gemini-flash-latest` / `gemini-3.5-flash-lite`) + 2B FFT + ELA | 2B FFT log-genlik spektrumu, JPEG ELA kontrast metrikleri, düşük çözünürlükte (`<300px`) VLM birincil otorite kalkanı |
| **🎬 Video Analizi** | `.mp4`, `.mov`, `.webm` vb. | Hızlı kare örnekleme + temel görsel sinyaller | Akıllı anahtar kare (Smart Keyframe) çıkarımı + hibrit piksel & VLM kare analizi | Zaman çizelgesi kare özetleri ve düşük çözünürlük/sıkıştırma koruma kalkanları |
| **💻 Kod & GitHub Analizi** | Python (`AST`), C/C++, JS/TS, Java, C#, Go, Rust, PHP, Ruby, HTML/CSS, LaTeX, Bash, SQL | **Qwen2.5-Coder-0.5B** (Base + Instruct) + çoklu dil stilometri | **Qwen2.5-Coder** (Code-Binoculars + Fast-DetectGPT + Top-5 Token Oranı) + Stilometri | Satır/blok bazlı AI şüphe ısı haritası, AST docstring/yorum yoğunluğu, stil kırılması (`snake_case`/`camelCase`) ve GitHub commit adli incelemesi |
| **🎙️ Ses Deepfake Analizi** | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` | Akustik ön tarama + spektral düzlük | **MelodyMachine/Deepfake-audio-detection-V2** (segment bazlı) + Akustik Adli Analiz | **Mel-Spektrogram** görselleştirmesi, yüksek frekans kesimi (vocoder izi) ve dahili ses oynatıcı |
| **✂️ Bölge SS + OCR** | Tarayıcı üzerindeki herhangi bir ekran bölgesi | `rapidocr-onnxruntime` ile anlık metin ayıklama | OCR metnini kullanıcı onay ekranından geçirip doğrudan tam metin motoruna aktarma | Kilitli PDF, slayt veya video karelerinden seçerek metin/görsel analizi |

### ⚖️ Kalibrasyon ve Karar Eşikleri

| AI Olasılık Bandı | Adli Karar | Açıklama |
| :---: | :--- | :--- |
| **%0 – %35** | 🟢 **İnsan Üretimi Olasılığı Yüksek** | Doğal istatistiksel pürüzlülük, revizyon/insan izleri veya tutarlı sensör/akustik sinyaller baskındır. |
| **%35 – %60** | 🟡 **Belirsiz / Hibrit / AI Destekli** | Kısmi yapay zekâ desteği, dil düzeltmesi (polishing) veya karışık sinyaller tespit edilmiştir. |
| **%60 – %100** | 🔴 **Yüksek AI / Manipülasyon Olasılığı** | Güçlü sinir ağı olasılık yakınsaması, sentetik frekans/anomali izleri veya VLM doğrulaması mevcuttur. |

### ✨ Öne Çıkan Mimari Özellikler

* **Çift Dilli Arayüz ve PDF Rapor (`TR | EN`):** Chrome yan panelinde ve yazdırılabilir PDF raporlarında (`report_print.html`) tam UTF-8 destekli anlık Türkçe/İngilizce geçişi.
* **Hibrit VLM & Düşük Çözünürlük Kalkanı:** `<300px` görsellerde analizi engellemek yerine piksel metriklerini bilgi notu olarak tutar ve anlamsal doğrulamada Gemini VLM'yi birincil otorite olarak kullanır.
* **Akıllı Pencere Örnekleme & CPU Koruması:** Uzun akademik PDF'lerde (20–30+ sayfa) CPU üzerinde bellek taşmasını önlemek için en fazla 5 temsili pencere ve 4 gömülü görsel taramasıyla ~25–45 saniyede tamamlanır; CPU modunda `float32`, CUDA GPU mevcutsa `bfloat16` kullanır.
* **Alıntılı Adli Kanıt Motoru:** Yalnızca AI kalıplarını değil; yazım/hece tekrarları, revizyon kaynaklı çift cümleler ve kaynakça biçim tutarsızlıkları gibi **insan yazımı karşı-kanıtlarını** da sayfa numarasıyla raporlar.
* **Gizlilik ve Yerel Öncelik:** İsteğe bağlı Gemini VLM özelliği açılmadığı sürece hiçbir dosya cihaz dışına çıkmaz. API anahtarları ve yerel ortam dosyaları `.gitignore` ile korunur.

### 🔌 Backend API Uç Noktaları

| Yöntem | Uç Nokta | Açıklama |
| :---: | :--- | :--- |
| `GET` | `/health` | Sunucu durumu, donanım (CPU/CUDA) ve aktif modül sağlık kontrolü |
| `POST` | `/analyze/text` | Ham metinler için Binoculars + Fast-DetectGPT + alıntılı adli kanıt analizi |
| `POST` | `/analyze/document` | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, `.tex` dosyaları için çok katmanlı analiz |
| `POST` | `/analyze/image` | Görseller için ViT/CLIP + 2B FFT + JPEG ELA + EXIF + opsiyonel Gemini VLM analizi |
| `POST` | `/analyze/video` | Video dosyaları için akıllı anahtar kare çıkarımı ve kare bazlı adli analiz |
| `POST` | `/analyze/code` | Çoklu dil Code-Binoculars + Fast-DetectGPT + AST/stilometri analizi |
| `POST` | `/analyze/audio` | Ses kayıtları için Deepfake sınıflandırması + Mel-spektrogram + akustik analiz |
| `POST` | `/ocr` | Seçili ekran görüntüsünden RapidOCR ile metin ayıklama |

### 📁 Proje Yapısı

```text
ai-detect-uygulama/
├── backend/
│   ├── analyzers/
│   │   ├── image_forensics.py     # ViT/CLIP + 2B FFT + JPEG ELA + EXIF + Hibrit VLM
│   │   ├── video_forensics.py     # Akıllı anahtar kare & video adli analiz motoru
│   │   └── ...                    # Metin, belge, ses ve kod analiz modülleri
│   ├── core/
│   │   ├── config.py              # Model yönlendirme, eşikler ve VLM yapılandırması
│   │   ├── vlm_analyzer.py        # Gemini VLM istemcisi ve anlamsal anomali ayrıştırıcı
│   │   ├── github_forensics.py    # GitHub repo & commit adli inceleme modülü
│   │   ├── forensic_evidence.py   # Alıntılı AI/İnsan kanıtları ve stil kırılması motoru
│   │   ├── model_manager.py       # Donanım uyumlu model yükleme ve bellek yönetimi
│   │   └── i18n.py                # Çift dilli (TR/EN) yerelleştirme katmanı
│   ├── main.py                    # FastAPI sunucusu (varsayılan port: 8000)
│   ├── requirements.txt           # Python bağımlılıkları
│   └── test_api.py                # Otomatik uç nokta doğrulama testleri
├── extension/
│   ├── manifest.json              # Chrome Manifest V3 yapılandırması
│   ├── sidepanel.html / .css      # Yan panel kullanıcı arayüzü
│   ├── api.js / app.js / render.js# API istemcisi, sekme akışı ve görselleştirme
│   ├── i18n.js                    # Eklenti TR/EN dil sözlüğü
│   ├── report_exporter.js         # PDF adli rapor veri hazırlayıcı
│   └── report_print.html / .js    # Yazdırılabilir PDF adli rapor şablonu
├── .gitignore                     # .env, config.json, .venv ve önbellek dışlama kuralları
└── README.md
```

### 🚀 Kurulum ve Çalıştırma

#### 1. Backend Sunucusu
```cmd
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\uvicorn main:app --host 127.0.0.1 --port 8000
```
*Doğrulama:* Tarayıcıda `http://127.0.0.1:8000/health` adresini açtığınızda `{"status": "ok"}` yanıtını görmelisiniz.

#### 2. Chrome Eklentisi
1. Chrome'da `chrome://extensions` adresine gidin.
2. Sağ üst köşeden **Geliştirici modu**nu açın.
3. **Paketlenmemiş öğe yükle** butonuna tıklayıp `extension/` klasörünü seçin.
4. Eklenti simgesine tıklayarak yan paneli açın; isteğe bağlı olarak Gemini API anahtarınızı arayüz ayarlarından ekleyip **Anlamsal Derin Analiz (VLM)** özelliğini etkinleştirebilirsiniz.

### ⚠️ Yasal ve Bilimsel Uyarı

> Yapay zekâ tespit skorları olasılıksal adli tahminlerdir; %100 kesinlik iddia etmezler. Tek başına disiplin, akademik veya hukuki delil olarak kullanılmamalı; mutlaka uzman insan incelemesiyle birlikte değerlendirilmelidir.

---

## 🇬🇧 English

**Multimodal AI Forensics & Transparency Suite** is a **local-first**, **white-box** AI forensic analysis platform for text, academic papers, slide decks, LaTeX/Overleaf drafts, images, videos, audio recordings, and source code.

Unlike opaque black-box detectors that output a single unexplained percentage, this suite combines **neural probability geometry (85%)** with **forensic & stylometric signals (15%)** to generate transparent, quoted, page-numbered, spectral, and printable **PDF forensic reports**.

### 📊 Analysis Modules & Engine Architecture

| Module | Supported Formats | ⚡ Fast Mode | 🎯 Maximum Accuracy Mode | 🔬 Forensic Evidence & Visualization |
| :--- | :--- | :--- | :--- | :--- |
| **📄 Text, Docs & LaTeX** | `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, `.tex` (Overleaf) | Lightweight multilingual AI-text classifier + Burstiness | **Qwen2.5** (Base + Instruct) Sliding-Window **Binoculars** + **Fast-DetectGPT** curvature + Stylometry | Per-section heatmap, page-numbered AI/Human quotes, Style-Shift Diagnosis, embedded image scanning, XML metadata (Gamma/Canva/Tome) |
| **🖼️ Image Forensics** | `.png`, `.jpg`, `.jpeg`, `.webp`, Screenshots | EXIF / PNG / C2PA metadata + JPEG ELA + 2D FFT | Pretrained **ViT / CLIP** AI-Image Detector + **Hybrid Gemini VLM** (`gemini-2.5-flash` / `gemini-flash-latest` / `gemini-3.5-flash-lite`) + 2D FFT + ELA | 2D FFT log-magnitude spectrum, JPEG ELA regional contrast, low-resolution (`<300px`) VLM primary-authority guardrail |
| **🎬 Video Forensics** | `.mp4`, `.mov`, `.webm`, etc. | Fast frame sampling + baseline visual cues | Smart Keyframe extraction + hybrid pixel & VLM frame analysis | Timeline keyframe summaries and low-res/compression guardrails |
| **💻 Code & GitHub Forensics** | Python (`AST`), C/C++, JS/TS, Java, C#, Go, Rust, PHP, Ruby, HTML/CSS, LaTeX, Bash, SQL | **Qwen2.5-Coder-0.5B** (Base + Instruct) + multi-language stylometry | **Qwen2.5-Coder** (Code-Binoculars + Fast-DetectGPT + Top-5 Token Rank) + Stylometry | Line/block AI suspicion heatmap, AST docstring/comment ratio, style-shift (`snake_case`/`camelCase`), and GitHub commit forensics |
| **🎙️ Audio Deepfake Forensics** | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` | Acoustic pre-scan + spectral flatness | **MelodyMachine/Deepfake-audio-detection-V2** (segment-based) + Acoustic Forensics | **Mel-Spectrogram** visualization, high-frequency vocoder cutoff detection, and inline audio player |
| **✂️ Region Capture + OCR** | Any browser viewport region | Instant text extraction via `rapidocr-onnxruntime` | User review & confirmation step before routing to the text engine | Selective analysis for locked PDFs, slides, and video frames |

### ⚖️ Calibration & Decision Thresholds

| AI Probability Range | Forensic Verdict | Interpretation |
| :---: | :--- | :--- |
| **0% – 35%** | 🟢 **Likely Human-Authored** | Natural statistical roughness, human revision cues, or authentic sensor/acoustic profiles dominate. |
| **35% – 60%** | 🟡 **Uncertain / Hybrid / AI-Assisted** | Partial AI assistance, language polishing, or mixed signals detected. |
| **60% – 100%** | 🔴 **High AI / Manipulation Probability** | Strong neural probability convergence, synthetic spectral/artifact signals, or VLM anomaly confirmation. |

### ✨ Key Architectural Highlights

* **Bilingual UI & PDF Reports (`TR | EN`):** Instant Turkish/English switching across the Chrome side panel and printable UTF-8 PDF forensic reports (`report_print.html`).
* **Hybrid VLM & Low-Res Guardrail:** For images under `300px`, instead of blocking analysis, pixel-level caveats are recorded as an informational note while Gemini VLM acts as the primary semantic authority.
* **Smart Window Sampling & CPU Safety:** Long academic PDFs (20–30+ pages) are evaluated across up to 5 representative windows and 4 embedded images to finish in ~25–45 seconds on CPU; automatically uses `float32` on CPU and `bfloat16` when CUDA GPU is available.
* **Quoted Forensic Evidence Engine:** Extracts both AI-polishing clichés and **human-authorship counter-evidence** (natural typos, revision duplicate sentences, bibliography formatting inconsistencies) with exact quotes and page numbers.
* **Privacy & Local-First Design:** All core analysis runs locally on your machine; nothing leaves your device unless you explicitly enable optional Gemini VLM analysis with your own API key. Sensitive files (`.env`, `config.json`, `.venv`) are excluded via `.gitignore`.

### 🔌 Backend API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Server status, hardware detection (CPU/CUDA), and active module health check |
| `POST` | `/analyze/text` | Binoculars + Fast-DetectGPT + quoted forensic evidence for raw text |
| `POST` | `/analyze/document` | Multi-layer forensic analysis for `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, `.tex` |
| `POST` | `/analyze/image` | ViT/CLIP + 2D FFT + JPEG ELA + EXIF + optional Gemini VLM image analysis |
| `POST` | `/analyze/video` | Smart keyframe extraction and frame-level forensic analysis for videos |
| `POST` | `/analyze/code` | Multi-language Code-Binoculars + Fast-DetectGPT + AST/stylometry analysis |
| `POST` | `/analyze/audio` | Deepfake audio classification + Mel-spectrogram + acoustic forensics |
| `POST` | `/ocr` | RapidOCR text extraction from captured screen regions |

### 📁 Project Structure

```text
ai-detect-uygulama/
├── backend/
│   ├── analyzers/
│   │   ├── image_forensics.py     # ViT/CLIP + 2D FFT + JPEG ELA + EXIF + Hybrid VLM
│   │   ├── video_forensics.py     # Smart keyframe & video forensics engine
│   │   └── ...                    # Text, document, audio, and code analyzers
│   ├── core/
│   │   ├── config.py              # Model routing, thresholds, and VLM config
│   │   ├── vlm_analyzer.py        # Gemini VLM client and semantic anomaly parser
│   │   ├── github_forensics.py    # GitHub repository & commit forensics module
│   │   ├── forensic_evidence.py   # Quoted AI/Human clues and style-shift engine
│   │   ├── model_manager.py       # Hardware-aware model loading & memory cleanup
│   │   └── i18n.py                # Bilingual (TR/EN) localization layer
│   ├── main.py                    # FastAPI server (default port: 8000)
│   ├── requirements.txt           # Python dependencies
│   └── test_api.py                # Automated endpoint verification tests
├── extension/
│   ├── manifest.json              # Chrome Manifest V3 configuration
│   ├── sidepanel.html / .css      # Side panel user interface
│   ├── api.js / app.js / render.js# API client, tab flow, and visualizations
│   ├── i18n.js                    # Extension TR/EN dictionary
│   ├── report_exporter.js         # PDF forensic report payload builder
│   └── report_print.html / .js    # Printable PDF forensic report template
├── .gitignore                     # Excludes .env, config.json, .venv, caches
└── README.md
```

### 🚀 Setup & Run

#### 1. Backend Server
```cmd
cd backend
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\uvicorn main:app --host 127.0.0.1 --port 8000
```
*Verification:* Open `http://127.0.0.1:8000/health` in your browser and confirm it returns `{"status": "ok"}`.

#### 2. Chrome Extension
1. Navigate to `chrome://extensions` in Chrome.
2. Enable **Developer mode** in the top-right corner.
3. Click **Load unpacked** and select the `extension/` directory.
4. Click the extension icon to open the side panel; optionally add your Gemini API key in settings to enable **Semantic Deep Analysis (VLM)**.

### ⚠️ Legal & Scientific Disclaimer

> AI detection scores are probabilistic forensic estimates and do not claim 100% certainty. They must not be used as standalone academic, disciplinary, or legal proof and should always be evaluated alongside expert human review.