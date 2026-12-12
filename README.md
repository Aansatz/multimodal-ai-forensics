# 🔍 Multimodal AI Forensics & Transparency (Local-First • TR / EN)

**[TR]** Tamamen yerel çalışan (**127.0.0.1:8000**, dış sunucuya veri göndermez), kalibre nöral modeller (**%85 Nöral Sinyal + %15 Adli / Stilometri Füzyonu**) üzerine kurulu **Python FastAPI** sunucusu ve **Chrome Eklentisi (Manifest V3 – Side Panel)**.  
**[EN]** A 100% local-first (**127.0.0.1:8000**, zero cloud data upload) multimodal AI detection & explainable forensics suite powered by a **Python FastAPI** backend and a **Chrome Extension (Manifest V3 – Side Panel)** with instant **TR | EN** language switching.

---

## ✨ Modüller / Modules (6 Tabs)

| Sekme / Tab | Endpoint | Türkçe Açıklama | English Description |
|---|---|---|---|
| **📄 Belge & Metin** *(Document & Text)* | `POST /analyze/text`<br>`POST /analyze/document` | Doğrudan metin, **Overleaf / LaTeX (`.tex`)**, `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`. Önsöz/matematik temizleme (`latex_cleaner.py`), bölüm ısı haritası, gömülü görsel taraması, XML AI-sunum izleri (`Gamma`, `Tome`, `Canva`) ve sayfa numaralı **Adli Kanıtlar** (AI parlatma kalıpları vs. insan yazım/taslak izleri + Stil Kırılması Teşhisi). | Raw prose, **Overleaf / LaTeX (`.tex`)**, `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`. Automatic LaTeX preamble/math stripping, per-section heatmap, embedded figure scanning, OOXML AI-builder metadata, and quoted page-numbered **Forensic Evidence** (LLM clichés vs. human draft artifacts + Style-Shift Diagnosis). |
| **🖼️ Görsel** *(Image)* | `POST /analyze/image` | Pretrained Swin/ViT dedektörleri (`Organika/sdxl-detector` + `umm-maybe/AI-image-detector`) + EXIF/C2PA/PNG metaverisi + 2B FFT log-genlik spektrumu ısı haritası. | Pretrained Swin/ViT ensemble + EXIF/C2PA/PNG provenance signatures + 2D FFT log-magnitude spectrum visualizer (resilient to WhatsApp/JPEG compression). |
| **💻 Kod** *(Code)* | `POST /analyze/code` | 20 uzantı (`.py`, `.cpp`, `.c`, `.h`, `.hpp`, `.js`, `.ts`, `.jsx`, `.tsx`, `.java`, `.cs`, `.go`, `.rs`, `.php`, `.rb`, `.html`, `.css`, `.tex`, `.sh`, `.sql`). `Qwen2.5-Coder` ile **Code-Binoculars**, **Fast-DetectGPT eğriliği ($d$)**, **İlk-5 token isabeti** ve **Satır Bazlı Şaşkınlık Isı Haritası**. | 20 code extensions with auto-detection. Dual-LM `Qwen2.5-Coder` computing **Code-Binoculars**, **Fast-DetectGPT curvature ($d$)**, **Top-5 hit rate & mean log-rank**, plus a **Line-by-Line Surprisal Heatmap**. |
| **🎙️ Ses** *(Audio)* | `POST /analyze/audio` | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`. `MelodyMachine/Deepfake-audio-detection-V2` (4 sn pencereler, tepe+ortalama füzyonu) + **Mel-Spektrogram PNG** + 8–12 kHz vokoder kesilmesi, spektral düzlük ve ZCR varyansı. | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`. Windowed Wav2Vec2 deepfake detection + dark-UI **Mel-Spectrogram PNG** + high-frequency vocoder roll-off, spectral flatness & ZCR variance. |
| **🎬 Video** *(Video)* | `POST /analyze/video` | `.mp4`, `.mov`, `.webm`, `.mkv` (≤ 50 MB). OpenCV ile doğrudan zaman damgası anahtar kare örnekleme (Hızlı: 3 kare, Maks: 5 kare, ≤512px) + ilk 15 sn 16 kHz ses deepfake analizi + `Sora`/`Runway`/`Kling`/`Pika`/`Luma`/`Veo`/`HeyGen`/`C2PA` konteyner imzaları (<30–45 sn CPU garantisi). | `.mp4`, `.mov`, `.webm`, `.mkv` (≤ 50 MB). Direct OpenCV keyframe seeking (3 frames Fast, 5 frames Max, ≤512px) + first-15s 16 kHz audio deepfake scan + `Sora`/`Runway`/`Kling`/`Pika`/`Luma`/`Veo`/`HeyGen`/`C2PA` container checks (<30–45s CPU budget). |
| **✂️ Ekran + OCR** *(Screenshot + OCR)* | `POST /ocr` | Aktif sekmede bölge seçimi → görsel adli analizi veya ONNX RapidOCR metin okuma → düzenlenebilir onay kutusu → metin analizi. | On-page region capture overlay → image forensics or pure-ONNX RapidOCR text extraction → editable confirmation step → neural text analysis. |

---

## ⚙️ Donanım Dostu Mimari & Kalibrasyon / Hardware-Aware Architecture

- **CPU `torch.float32` Hız Kuralı / Native CPU `float32` Rule:** CPU üzerinde 10–20× yavaş emülasyona yol açan `bfloat16` **asla** kullanılmaz; CPU'da daima yerel AVX2 `torch.float32`, yalnızca CUDA GPU varsa `bfloat16`/`float16` seçilir.
- **Tek-Slot Bellek Yöneticisi (`backend/core/model_manager.py`):** Aynı anda birden fazla ağır model RAM'de tutulmaz; her aşama sonrasında `del model; gc.collect()` çalıştırılır.
- **Standart Karar Bantları / Calibrated Verdict Bands:**
  - `0–35%`: **İnsan Üretimi** / *Likely Human*
  - `35–60%`: **Hibrit veya AI Destekli (Belirsiz)** / *Hybrid or AI-Assisted (Uncertain)*
  - `60–100%`: **Yüksek AI Olasılığı** / *Likely AI-Generated*
- **Veri Yeterliliği Koruması / Data Sufficiency Guardrail (`low_confidence: true`):** Kod `< 30` token, metin `< 60` kelime, ses `< 2` sn olduğunda yanıltıcı skor üretilmez.

---

## 🚀 Kurulum ve Çalıştırma / Setup & Running

### 1) Backend (FastAPI — `http://127.0.0.1:8000`)

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# İsteğe bağlı: modelleri önceden önbelleğe indirmek için / Optional: pre-cache models
.\.venv\Scripts\python.exe download_models.py
# Sunucuyu başlat / Start server
.\.venv\Scripts\python.exe main.py
```
*(Alternatif olarak Windows'ta `backend\start_backend.bat` dosyasına çift tıklayabilirsiniz / Or double-click `backend\start_backend.bat`.)*

### 2) Chrome Eklentisi / Chrome Extension (`extension/`)

1. **[TR]** Chrome adres çubuğuna `chrome://extensions` yazın ve sağ üstten **Geliştirici modu**nu açın.  
   **[EN]** Open `chrome://extensions` in Chrome and enable **Developer mode** (top right).
2. **[TR]** **Paketlenmemiş öğe yükle** düğmesine tıklayıp bu depodaki `extension/` klasörünü seçin.  
   **[EN]** Click **Load unpacked** and select the `extension/` folder from this repository.
3. **[TR]** Eklentiyi araç çubuğuna sabitleyin (📌) ve simgesine tıklayarak sağda **Yan Panel**i açın (`🟢 Backend bağlı`).  
   **[EN]** Pin the extension (📌) and click its icon to open the **Side Panel** (`🟢 Backend online`).

---

## 📁 Proje Yapısı / Project Structure

```text
├── .gitignore
├── README.md
├── backend/
│   ├── main.py                       # FastAPI v2 server & async job endpoints
│   ├── ocr_engine.py                 # Pure-Python ONNX RapidOCR engine
│   ├── download_models.py            # Optional Hugging Face model pre-fetcher
│   ├── requirements.txt
│   ├── start_backend.bat
│   ├── core/
│   │   ├── config.py                 # Modes, limits, timeouts & CPU/GPU model pairs
│   │   ├── model_manager.py          # Single-slot float32/CUDA lazy loader & Dual-LM pass
│   │   ├── calibration.py            # 85/15 fusion, sigmoid curves & verdict bands
│   │   ├── forensic_evidence.py      # Quoted AI clichés, human typos & style-shift diagnosis
│   │   ├── latex_cleaner.py          # Overleaf / LaTeX preamble & math stripper
│   │   └── i18n.py                   # Bilingual {tr, en} backend payloads
│   └── analyzers/
│       ├── text_forensics.py         # Hybrid Dual-LM + RoBERTa + continuous stylometry
│       ├── document_forensics.py     # PDF / PPTX / DOCX / TEX / MD + embedded images
│       ├── code_forensics.py         # 20-extension Code-Binoculars + line heatmap
│       ├── image_forensics.py        # Swin/ViT ensemble + EXIF/C2PA + 2D FFT
│       ├── audio_forensics.py        # Wav2Vec2 deepfake + Mel-Spectrogram + acoustics
│       └── video_forensics.py        # OpenCV keyframe seeking + 15s audio + container tags
└── extension/
    ├── manifest.json                 # Chrome Extension Manifest V3 (Side Panel)
    ├── sidepanel.html                # 6-tab responsive dark UI
    ├── sidepanel.css
    ├── i18n.js                       # Instant TR | EN dictionary
    ├── api.js                        # Async job polling & instant cancellation
    ├── render.js                     # Pure bilingual HTML renderers & heatmaps
    ├── app.js                        # Tab controllers, 50 MB video guard & state
    ├── background.js                 # Service worker & tab capture coordinator
    ├── overlay.js                    # Draggable on-page region selector
    └── icons/
```
