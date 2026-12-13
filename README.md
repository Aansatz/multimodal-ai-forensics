# 🔍 Multimodal AI Forensics & Transparency (Local-First • TR / EN)

**[TR]** Tamamen yerel çalışan (**127.0.0.1:8000**, dış sunucuya veri göndermez), kalibre nöral modeller (**%85 Nöral Sinyal + %15 Adli / Stilometri Füzyonu**) üzerine kurulu **Python FastAPI** sunucusu ve **Chrome Eklentisi (Manifest V3 – Side Panel)**.  
**[EN]** A 100% local-first (**127.0.0.1:8000**, zero cloud data upload) multimodal AI detection & explainable forensics suite powered by a **Python FastAPI** backend and a **Chrome Extension (Manifest V3 – Side Panel)** with instant **TR | EN** language switching.

---

## 🛡️ Why Local-First & White-Box? / Neden Yerel ve Açıklanabilir?

Most commercial AI detectors operate as opaque cloud black boxes that upload sensitive manuscripts, proprietary source code, and confidential student submissions to external third-party servers while returning an unexplained single percentage score. By contrast, this platform executes every neural language model, vision transformer, and acoustic deepfake classifier locally on your own hardware, ensuring complete data sovereignty, reproducible white-box telemetry, and zero external network leakage.

Çoğu ticari yapay zekâ tespit aracı; hassas akademik makaleleri, kurumsal kaynak kodlarını ve kişisel belgeleri üçüncü taraf bulut sunucularına yükleyen kapalı kutu servisler olarak çalışır. Bu platform ise tüm nöral dil modellerini, görsel dönüştürücüleri ve akustik deepfake sınıflandırıcılarını doğrudan kendi bilgisayarınızda çalıştırarak tam veri mahremiyeti ve şeffaf matematiksel metrikler sunar.

## 🔬 Forensic Evidence / Açıklanabilir Adli Kanıtlar

Rather than asking reviewers to blindly trust a single probability number, the forensic engine extracts verifiable, page-numbered linguistic evidence from both sides of the hypothesis. Specifically, it pinpoints formulaic LLM polishing clichés alongside organic human revision artifacts—such as truncated word-stem stutters, near-duplicate draft sentences, and manual citation inconsistencies—accurately distinguishing fully synthetic text from human-authored research edited for language clarity.

Tek bir olasılık yüzdesine körü körüne güvenmek yerine adli kanıt motoru hipotezin her iki yönünden de sayfa numaralı ve tam alıntılı kanıtlar çıkarır. Belgedeki LLM akademik parlatma kalıpları ile organik insan taslak/düzeltme izlerini yan yana göstererek sıfırdan AI üretimi ile insan araştırması üzerine yapılan dil düzeltmesini (AI polishing) net biçimde ayırt eder.

---

## ✨ Modüller / Modules (6 Tabs)

| Sekme / Tab | Endpoint | Türkçe Açıklama | English Description |
|---|---|---|---|
| **📄 Belge & Metin** *(Document & Text)* | `POST /analyze/text`<br>`POST /analyze/document` | Doğrudan metin, **Overleaf / LaTeX (`.tex`)**, `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`. Markdown ve LaTeX temizleme, bölüm ısı haritası, gömülü görsel taraması, XML AI-sunum izleri (`Gamma`, `Tome`, `Canva`) ve sayfa numaralı **Adli Kanıtlar**. | Raw prose, **Overleaf / LaTeX (`.tex`)**, `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`. Automatic Markdown & LaTeX stripping, per-section heatmap, embedded figure scanning, OOXML AI-builder metadata, and quoted **Forensic Evidence**. |
| **🖼️ Görsel** *(Image)* | `POST /analyze/image` | Pretrained Swin/ViT dedektörleri (`Organika/sdxl-detector` + `umm-maybe/AI-image-detector`) + Dijital Ekran Görüntüsü / UI koruması + EXIF/C2PA/PNG metaverisi + 2B FFT spektrumu. | Pretrained Swin/ViT ensemble + OpenCV Digital UI/Screenshot false-positive guardrail + EXIF/C2PA/PNG provenance + 2D FFT spectrum visualizer. |
| **💻 Kod** *(Code)* | `POST /analyze/code` | 20 uzantı (`.py`, `.cpp`, `.c`, `.h`, `.hpp`, `.js`, `.ts`, `.jsx`, `.tsx`, `.java`, `.cs`, `.go`, `.rs`, `.php`, `.rb`, `.html`, `.css`, `.tex`, `.sh`, `.sql`). `Qwen2.5-Coder` ile **Code-Binoculars**, **Fast-DetectGPT eğriliği ($d$)**, **İlk-5 token isabeti** ve **Satır Bazlı Şaşkınlık Isı Haritası**. | 20 code extensions with auto-detection. Dual-LM `Qwen2.5-Coder` computing **Code-Binoculars**, **Fast-DetectGPT curvature ($d$)**, **Top-5 hit rate & mean log-rank**, plus a **Line-by-Line Surprisal Heatmap**. |
| **🎙️ Ses** *(Audio)* | `POST /analyze/audio` | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`. `MelodyMachine/Deepfake-audio-detection-V2` (4 sn pencereler) + **Mel-Spektrogram PNG** + 8–12 kHz vokoder kesilmesi, spektral düzlük ve ZCR varyansı. | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac`. Windowed Wav2Vec2 deepfake detection + dark-UI **Mel-Spectrogram PNG** + high-frequency vocoder roll-off, spectral flatness & ZCR variance. |
| **🎬 Video** *(Video)* | `POST /analyze/video` | `.mp4`, `.mov`, `.webm`, `.mkv` (≤ 50 MB). OpenCV ile anahtar kare örnekleme (Hızlı: 3, Maks: 5 kare, ≤512px) + ilk 15 sn 16 kHz ses deepfake analizi + `Sora`/`Runway`/`Kling`/`Pika`/`Luma`/`Veo`/`HeyGen`/`C2PA` imzaları (<45 sn CPU). | `.mp4`, `.mov`, `.webm`, `.mkv` (≤ 50 MB). Direct OpenCV keyframe seeking (3 Fast, 5 Max, ≤512px) + first-15s 16 kHz audio deepfake scan + `Sora`/`Runway`/`Kling`/`Pika`/`Luma`/`Veo`/`HeyGen`/`C2PA` container checks (<45s CPU). |
| **✂️ Ekran + OCR** *(Screenshot + OCR)* | `POST /ocr` | Aktif sekmede bölge seçimi → görsel adli analizi veya satır sıralı & gürültü filtreli ONNX RapidOCR metin okuma → düzenlenebilir onay kutusu → metin analizi. | On-page region capture overlay → image forensics or row-ordered noise-filtered ONNX RapidOCR text extraction → editable confirmation step → neural text analysis. |

---

## ⚙️ Donanım Dostu Mimari & Kalibrasyon / Hardware-Aware Architecture

- **CPU `torch.float32` Hız Kuralı / Native CPU `float32` Rule:** CPU üzerinde 10–20× yavaş emülasyona yol açan `bfloat16` **asla** kullanılmaz; CPU'da daima yerel AVX2 `torch.float32`, yalnızca CUDA GPU varsa `bfloat16`/`float16` seçilir.
- **Tek-Slot Bellek Yöneticisi (`backend/core/model_manager.py`):** Aynı anda birden fazla ağır model RAM'de tutulmaz; her aşama sonrasında `del model; gc.collect()` çalıştırılır.
- **Standart Karar Bantları / Calibrated Verdict Bands:**
  - `0–35%`: **İnsan Üretimi** / *Likely Human*
  - `35–60%`: **Hibrit veya AI Destekli (Belirsiz)** / *Hybrid or AI-Assisted (Uncertain)*
  - `60–100%`: **Yüksek AI Olasılığı** / *Likely AI-Generated*

---

## 🚀 Kurulum ve Çalıştırma / Setup & Running

### 1) Backend (FastAPI — `http://127.0.0.1:8000`)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_models.py   # optional pre-cache
.\.venv\Scripts\python.exe main.py
```
*(Windows: `backend\start_backend.bat` dosyasına çift tıklayarak da başlatabilirsiniz.)*

### 2) Chrome Eklentisi / Chrome Extension (`extension/`)

1. Chrome'da `chrome://extensions` sayfasını açın ve sağ üstten **Geliştirici modu / Developer mode** anahtarını etkinleştirin.
2. **Paketlenmemiş öğe yükle / Load unpacked** butonuna tıklayıp `extension/` klasörünü seçin.
3. Eklentiyi sabitleyin (📌) ve simgesine tıklayarak sağda **Yan Panel / Side Panel**i açın (`🟢 Backend bağlı`).

---

## ⚠️ Disclaimer / Yasal ve Etik Uyarı

Statistical and neural AI detection signals represent probabilistic forensic estimates rather than infallible cryptographic proof. Results may vary on heavily edited hybrid drafts, short excerpts, or domain-specific technical jargon, and should always be interpreted alongside human domain judgment rather than used as sole evidence for punitive academic or legal decisions.

İstatistiksel ve nöral yapay zekâ tespit sinyalleri kesin kanıt değil, olasılıksal adli tahminlerdir. Sonuçlar yoğun biçimde düzenlenmiş hibrit metinlerde veya kısa kesitlerde değişkenlik gösterebilir; akademik veya hukuki kararlarda tek başına kesin delil olarak kullanılmamalı, uzman değerlendirmesiyle birlikte yorumlanmalıdır.
