# 🛡️ Multimodal AI Forensics & Transparency Suite (v2.1)

[🇹🇷 Türkçe](#-türkçe) | [🇬🇧 English](#-english)

---

## 🇹🇷 Türkçe

Metin, akademik belge, sunum, LaTeX/Overleaf taslakları, görseller, ses kayıtları ve kaynak kodlar için **yerel-öncelikli (Local-First)** ve **açıklanabilir (White-Box)** yapay zekâ adli analiz platformu.

### ✨ Öne Çıkan Özellikler

* **Çift Dilli Arayüz (`TR | EN`):** Chrome eklentisinde ve yazdırılabilir PDF adli raporlarında anlık Türkçe / İngilizce geçişi.
* **Hızlı ve Maksimum Doğruluk Modları:**
  * **⚡ Hızlı Mod:** Düşük gecikmeli olasılık tahmini ve seri tarama.
  * **🎯 Maksimum Doğruluk Modu:** Sinir ağı odaklı (%85 Nöral + %15 Adli/Stilometri) puanlama, düşük çözünürlüklü görsellerde (`<300px`) VLM anlamsal doğrulama önceliği ve ayrıntılı kanıt dökümü.
* **🖼️ Hibrit Görsel Adli Analizi:** EXIF/metadata kontrolü, JPEG ELA, 2B FFT frekans spektrumu ve Gemini VLM (`gemini-3.5-flash-lite` / `gemini-flash-latest`) destekli anlamsal/anomali analizi.
* **📄 Belge, Sunum & LaTeX Analizi:** `.pdf`, `.pptx`, `.docx`, `.txt`, `.md` ve `.tex` / Overleaf içeriklerini analiz eder; bölüm bazlı ısı haritası, gömülü görsel taraması, XML metadata kontrolü, alıntılı adli kanıtlar ve stil kırılması teşhisi sunar.
* **💻 Çoklu Dil Kod & GitHub Analizi:** Python (`AST`) başta olmak üzere C/C++, JS/TS, Java, C#, Go, Rust ve diğer dillerde sinir ağı tabanlı (Code-Binoculars + Fast-DetectGPT) ve stilometrik inceleme.
* **🎙️ Ses Deepfake & Akustik Analizi:** `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` kayıtları için derin öğrenme tabanlı ses tespiti, Mel-spektrogram görselleştirmesi ve yüksek frekans kesim (vocoder) analizi.
* **✂️ Bölgesel Ekran Görüntüsü + OCR & Raporlama:** Tarayıcıdan seçilen bölgeden OCR ile metin okuma, kullanıcı onayı sonrası analize aktarma ve yazdırılabilir PDF rapor çıktısı alma.

### 📁 Proje Yapısı

```text
ai detect uygulama/
├── backend/
│   ├── analyzers/          # Görsel, video, ses, kod ve belge analiz modülleri
│   ├── core/               # Yapılandırma, VLM analizi, GitHub adli analizi, kanıtlar, i18n
│   ├── main.py             # FastAPI sunucusu (varsayılan port: 8000)
│   └── requirements.txt
├── extension/              # Chrome Manifest V3 eklentisi ve PDF rapor arayüzü
├── .gitignore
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

#### 2. Chrome Eklentisi
1. Tarayıcıda `chrome://extensions` adresini açın.
2. Sağ üstten **Geliştirici modu**nu aktif edin.
3. **Paketlenmemiş öğe yükle** butonuna tıklayıp `extension/` klasörünü seçin.

### ⚖️ Yasal ve Bilimsel Uyarı

Yapay zekâ tespit skorları olasılıksal adli tahminlerdir; tek başına kesin delil olarak kullanılmamalı, uzman incelemesiyle birlikte değerlendirilmelidir.

---

## 🇬🇧 English

A **local-first**, **white-box** AI forensic analysis platform for text, academic documents, presentations, LaTeX/Overleaf drafts, images, audio recordings, and source code.

### ✨ Key Features

* **Bilingual Interface (`TR | EN`):** Instant Turkish and English switching across the Chrome extension and printable PDF forensic reports.
* **Fast & Maximum Accuracy Modes:**
  * **⚡ Fast Mode:** Low-latency probability estimation and streamlined scanning.
  * **🎯 Maximum Accuracy Mode:** Neural-first scoring (85% Neural + 15% Forensic/Stylometry), VLM semantic priority on low-resolution images (`<300px`), and detailed evidence breakdowns.
* **🖼️ Hybrid Image Forensics:** Combines EXIF/metadata inspection, JPEG ELA, 2D FFT frequency spectrum analysis, and Gemini VLM (`gemini-3.5-flash-lite` / `gemini-flash-latest`) semantic anomaly detection.
* **📄 Document, Presentation & LaTeX Analysis:** Analyzes `.pdf`, `.pptx`, `.docx`, `.txt`, `.md`, and `.tex` / Overleaf content with per-section heatmaps, embedded image scans, XML metadata checks, quoted forensic evidence, and style-shift diagnosis.
* **💻 Multi-Language Code & GitHub Forensics:** Neural (Code-Binoculars + Fast-DetectGPT) and stylometric analysis across Python (`AST`), C/C++, JS/TS, Java, C#, Go, Rust, and other languages.
* **🎙️ Audio Deepfake & Acoustic Forensics:** Deepfake voice detection, Mel-spectrogram visualization, and high-frequency vocoder cutoff analysis for `.wav`, `.mp3`, `.ogg`, `.m4a`, and `.flac` files.
* **✂️ Region Screenshot + OCR & Export:** Captures any screen region from the extension, extracts text via OCR with user confirmation, and exports printable PDF forensic reports.

### 📁 Project Structure

```text
ai detect uygulama/
├── backend/
│   ├── analyzers/          # Image, video, audio, code, and document analyzers
│   ├── core/               # Config, VLM analyzer, GitHub forensics, evidence, i18n
│   ├── main.py             # FastAPI server (default port: 8000)
│   └── requirements.txt
├── extension/              # Chrome Manifest V3 extension and PDF report view
├── .gitignore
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

#### 2. Chrome Extension
1. Open `chrome://extensions` in your browser.
2. Enable **Developer mode** in the top-right corner.
3. Click **Load unpacked** and select the `extension/` folder.

### ⚖️ Legal & Scientific Disclaimer

AI detection scores are probabilistic forensic estimates; they should not be used as standalone proof and should be evaluated alongside expert review.