"""Bilingual (TR / EN) label tables. Every user-facing string is returned as {"tr": ..., "en": ...}."""
from __future__ import annotations

from typing import Dict

Label = Dict[str, str]


def L(tr: str, en: str) -> Label:
    return {"tr": tr, "en": en}


VERDICTS: Dict[str, Label] = {
    "likely_human": L("İnsan Üretimi", "Likely Human"),
    "hybrid": L("Hibrit veya AI Destekli (Belirsiz)", "Hybrid or AI-Assisted (Uncertain)"),
    "likely_ai": L("Yüksek AI Olasılığı", "Likely AI-Generated"),
    "insufficient": L("Yetersiz Veri (Düşük Güven)", "Insufficient Data (Low Confidence)"),
}

AUDIO_VERDICTS: Dict[str, Label] = {
    "likely_human": L("Gerçek İnsan Sesi", "Likely Genuine Voice"),
    "hybrid": L("Şüpheli / Kısmen Sentetik Olabilir", "Suspicious / Possibly Partly Synthetic"),
    "likely_ai": L("Yüksek Deepfake / Sentetik Ses Olasılığı", "Likely Deepfake / Synthetic Voice"),
    "insufficient": L("Yetersiz Veri (Düşük Güven)", "Insufficient Data (Low Confidence)"),
}

MODE_NAMES: Dict[str, Label] = {
    "fast": L("Hızlı Mod", "Fast Mode"),
    "max": L("Maksimum Doğruluk", "Maximum Accuracy"),
}

BADGES: Dict[str, Label] = {
    "fast": L("Hızlı Olasılık Tahmini", "Fast Probability Estimate"),
    "max": L("Maksimum Doğruluk – Kalibre Nöral Analiz", "Maximum Accuracy – Calibrated Neural Analysis"),
}

WARNINGS: Dict[str, Label] = {
    "low_confidence_code": L(
        "Kod çok kısa (30 tokenın altında); güvenilir bir skor üretilemez. Daha uzun bir kod parçası gönderin.",
        "The code is too short (< 30 tokens); a reliable score cannot be produced. Submit a longer snippet.",
    ),
    "low_confidence_text": L(
        "Metin çok kısa (60 kelimenin altında); sonuç yanıltıcı olabilir. Daha uzun bir metin gönderin.",
        "The text is too short (< 60 words); the result may be misleading. Submit a longer text.",
    ),
    "low_confidence_audio": L(
        "Ses kaydı 2 saniyeden kısa; güvenilir bir skor üretilemez.",
        "The audio clip is shorter than 2 seconds; a reliable score cannot be produced.",
    ),
    "low_confidence_image": L(
        "Görsel çok küçük; sınıflandırıcı güvenilir sonuç veremeyebilir.",
        "The image is very small; the classifier may not be reliable.",
    ),
    "sampled": L(
        "Uzun belge başlangıç/giriş, orta bölümler ve sonuç kısmından eşit dağılımlı en fazla 5 temsilî pencere ile tarandı.",
        "Long document was analyzed across up to 5 evenly distributed representative windows (intro, middle sections, conclusion).",
    ),
    "timeout_partial": L(
        "Süre sınırına yaklaşıldığı için tamamlanan adımlarla güvenli şekilde sonuçlandırıldı.",
        "Finalized safely with completed steps upon approaching the timeout guard.",
    ),
    "latex_cleaned": L(
        "LaTeX / Overleaf kaynağı algılandı: önsöz, matematik blokları ve komutlar temizlenerek düz metin analiz edildi.",
        "LaTeX / Overleaf source detected: preamble, math blocks, and macros were stripped before prose analysis.",
    ),
    "markdown_cleaned": L(
        "Markdown biçimlendirme gürültüsü (tablolar, kod blokları, rozetler, başlıklar) temizlenerek düz cümleler analiz edildi.",
        "Markdown formatting noise (tables, code fences, badges, headings) was stripped before scoring clean prose.",
    ),
    "fragmented_input": L(
        "Tablo, dosya listesi veya bozuk OCR metni tespit edildi. Güvenilir AI tespiti için en az 2–3 cümlelik düz paragraf seçin.",
        "Table, file list, or noisy OCR text detected. For reliable AI detection, select clean prose paragraphs (at least 2–3 full sentences).",
    ),
    "video_audio_capped": L(
        "CPU hız sınırı kapsamında videonun ses kanalının ilk 15 saniyesi analiz edildi.",
        "Analyzed the first 15 seconds of the video's audio track for fast CPU execution.",
    ),
    "video_no_audio": L(
        "Videoda ses kanalı bulunamadı veya sessiz; karar görsel kareler ve konteyner analizine dayandırıldı.",
        "No active audio track found in video; verdict is based on visual keyframes and container forensics.",
    ),
    "classifier_english_only": L(
        "Hızlı mod sınıflandırıcısı İngilizce için eğitilmiştir; Türkçe/diğer diller için kalibre dil modeli sinyali kullanıldı.",
        "The fast-mode classifier is trained on English; a calibrated language-model signal was used for Turkish/other languages.",
    ),
    "classifier_unavailable": L(
        "Nöral sınıflandırıcı yüklenemedi; sonuç yalnızca destekleyici sinyallere dayanıyor ve güvenilirliği düşük.",
        "The neural classifier could not be loaded; the result relies only on supporting signals and has low reliability.",
    ),
    "fallback_model": L(
        "Bellek yetersiz olduğu için yedek (daha küçük) model kullanıldı.",
        "A fallback (smaller) model was used because of limited memory.",
    ),
    "heuristic_only": L(
        "Bu sonuç olasılıksal bir tahmindir; kesin kanıt değildir.",
        "This result is a probabilistic estimate, not definitive proof.",
    ),
    "language_guess": L(
        "Programlama dili otomatik algılandı; yanlışsa açılır menüden seçin.",
        "The programming language was auto-detected; choose it from the dropdown if it is wrong.",
    ),
    "no_text_layer": L(
        "Belgede metin katmanı bulunamadı (taranmış belge olabilir). Gömülü görseller yine de analiz edildi.",
        "No text layer was found in the document (it may be scanned). Embedded images were still analyzed.",
    ),
    "audio_decoder_fallback": L(
        "Ses dosyası ffmpeg yedek çözücüsü ile okundu.",
        "The audio file was decoded with the ffmpeg fallback decoder.",
    ),
    "audio_classifier_fallback": L(
        "Birincil deepfake modeli yüklenemedi; yedek model kullanıldı.",
        "The primary deepfake model could not be loaded; the fallback model was used.",
    ),
    "uncalibrated": L(
        "Bu model için kalibrasyon dosyası bulunamadı; varsayılan kalibrasyon kullanıldı.",
        "No calibration file was found for this model; default calibration was used.",
    ),
}

ERRORS: Dict[str, Label] = {
    "empty_input": L("Boş girdi gönderildi.", "Empty input was submitted."),
    "unsupported_file": L("Desteklenmeyen dosya türü.", "Unsupported file type."),
    "invalid_document": L("Belge okunamadı veya bozuk.", "The document could not be read or is corrupt."),
    "invalid_image": L("Geçersiz veya desteklenmeyen görsel.", "Invalid or unsupported image."),
    "invalid_audio": L("Ses dosyası çözülemedi.", "The audio file could not be decoded."),
    "invalid_video": L("Video dosyası okunamadı veya bozuk.", "The video file could not be decoded or is corrupt."),
    "video_too_large": L(
        "Video dosyası 50 MB sınırını aşıyor. Lütfen 50 MB altında bir video yükleyin.",
        "Video file exceeds the 50 MB limit. Please upload a video smaller than 50 MB.",
    ),
    "model_load_failed": L(
        "Model yüklenemedi (internet bağlantısı, disk veya bellek sorunu olabilir).",
        "Model could not be loaded (network, disk or memory problem).",
    ),
    "ocr_unavailable": L("OCR motoru kullanılamıyor.", "OCR engine is unavailable."),
    "too_large": L("Dosya çok büyük.", "File is too large."),
    "cancelled": L("İşlem iptal edildi.", "Operation cancelled."),
    "timeout": L(
        "Analiz 120 saniyelik zaman aşımı sınırını aştı ve durduruldu.",
        "Analysis exceeded the 120-second timeout limit and was stopped.",
    ),
    "bad_mode": L("Geçersiz analiz modu.", "Invalid analysis mode."),
    "unknown": L("Beklenmeyen hata.", "Unexpected error."),
}

STAGES: Dict[str, Label] = {
    "queued": L("Sırada bekliyor…", "Waiting in queue…"),
    "loading_models": L("Modeller yükleniyor…", "Loading models…"),
    "extracting": L("İçerik çıkarılıyor…", "Extracting content…"),
    "observer_pass": L("Gözlemci model taraması", "Observer model pass"),
    "performer_pass": L("Uygulayıcı model taraması", "Performer model pass"),
    "classifying": L("Nöral sınıflandırıcı çalışıyor", "Neural classifier running"),
    "images": L("Gömülü görseller analiz ediliyor", "Analyzing embedded images"),
    "acoustic": L("Akustik analiz", "Acoustic analysis"),
    "video_frames": L("Video kareleri taranıyor", "Scanning video keyframes"),
    "video_audio": L("Video ses kanalı inceleniyor", "Analyzing video audio track"),
    "scanning": L("Taranıyor", "Scanning"),
    "finalizing": L("Sonuçlar birleştiriliyor…", "Fusing results…"),
}


def verdict_payload(key: str, table: Dict[str, Label] = VERDICTS) -> dict:
    return {"key": key, "label": table[key]}


def warning_payload(key: str) -> dict:
    return {"key": key, "label": WARNINGS[key]}


def error_payload(key: str, detail: str = "") -> dict:
    return {"key": key, "label": ERRORS.get(key, ERRORS["unknown"]), "detail": detail}
