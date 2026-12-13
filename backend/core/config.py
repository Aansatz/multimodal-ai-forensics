"""Central configuration: analysis modes, CPU/GPU model registry, window sampling, timeouts, and guardrails."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

HOST = "127.0.0.1"
PORT = 8000

HAS_CUDA = torch.cuda.is_available()

# Hard per-request timeout guard (seconds) so requests never hang indefinitely
ANALYSIS_TIMEOUT_SECONDS = float(os.environ.get("ANALYSIS_TIMEOUT_SECONDS", "120.0"))
VIDEO_TIMEOUT_SECONDS = float(os.environ.get("VIDEO_TIMEOUT_SECONDS", "45.0"))

# --------------------------------------------------------------------------------------- modes
MODES = ("fast", "max")
DEFAULT_MODE = "fast"
MODE_ALIASES = {"balanced": "max", "maximum": "max", "accurate": "max", "hizli": "fast"}


def normalize_mode(mode: Optional[str]) -> str:
    m = (mode or DEFAULT_MODE).strip().lower()
    m = MODE_ALIASES.get(m, m)
    if m not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return m


# --------------------------------------------------------------------------------------- fusion
NEURAL_WEIGHT = 0.85      # calibrated neural signal (primary evidence)
HEURISTIC_WEIGHT = 0.15   # stylometry / forensics (supporting evidence)

# Verdict bands (percent): [0, 35) human, [35, 60) hybrid / uncertain, [60, 100] AI
BAND_HUMAN_MAX = 35.0
BAND_HYBRID_MAX = 60.0

# --------------------------------------------------------------------------------------- guardrails
MIN_CODE_TOKENS = 30
MIN_TEXT_WORDS = 60
MIN_AUDIO_SECONDS = 2.0
MIN_IMAGE_SIDE = 48
LOW_RES_IMAGE_SIDE = 300  # <300px triggers low_resolution guardrail when VLM is OFF

MAX_TEXT_CHARS = 3_000_000
MAX_UPLOAD_BYTES = 80 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024  # strict 50 MB guardrail for CPU-fast video forensics
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_AUDIO_SECONDS = 30 * 60

VIDEO_KEYFRAMES = {"fast": 3, "max": 5}
VIDEO_CANDIDATE_FRAMES = 18  # lightweight candidates scored for sharpness, brightness & scene diversity
VIDEO_MAX_FRAME_SIDE = 512
VIDEO_AUDIO_MAX_SECONDS = 15.0

VLM_TIMEOUT_SECONDS = 25.0
VLM_MODELS = ("gemini-2.5-flash", "gemini-flash-latest", "gemini-3.5-flash-lite")
GITHUB_API_TIMEOUT_SECONDS = 15.0
GITHUB_MAX_COMMITS = 20
GITHUB_MAX_SAMPLE_FILES = 2


# --------------------------------------------------------------------------------------- neural models
@dataclass(frozen=True)
class LMPair:
    key: str                 # calibration domain key
    observer: str
    performer: str
    window: int              # max_length tokens per window
    stride: Optional[int]    # None -> non-overlapping windows
    max_windows: Optional[int] = 5  # evenly distributed representative windows across long inputs


# CPU-Safe Max Accuracy Model Size:
#   - On CUDA GPUs: uses 1.5B Base + Instruct in native GPU bfloat16/float16.
#   - On CPU (no CUDA): uses fast 0.5B Base + Instruct in native AVX2 float32 (NEVER CPU bfloat16!)
#     with max_length=256 and up to 5 evenly distributed windows (intro, middle sections, conclusion),
#     finishing full academic PDFs in ~20-45 seconds.
if HAS_CUDA:
    CODE_LM = {
        "fast": LMPair("code_05b", "Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct", 256, None, max_windows=3),
        "max": LMPair("code_15b", "Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", 384, 192, max_windows=5),
    }
    TEXT_LM = {
        "fast": LMPair("text_05b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 256, None, max_windows=3),
        "max": LMPair("text_15b", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 256, 128, max_windows=5),
    }
else:
    CODE_LM = {
        "fast": LMPair("code_05b", "Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct", 256, None, max_windows=3),
        "max": LMPair("code_05b", "Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct", 256, 128, max_windows=5),
    }
    TEXT_LM = {
        "fast": LMPair("text_05b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 256, None, max_windows=3),
        "max": LMPair("text_05b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", 256, 128, max_windows=5),
    }

TEXT_CLASSIFIER = "fakespot-ai/roberta-base-ai-text-detection-v1"
TEXT_SECTION_WORDS = 180
TEXT_SECTION_STRIDE = {"fast": 180, "max": 140}
MAX_TEXT_HEATMAP_SECTIONS = 24  # caps visual UI cards on very long books/theses

IMAGE_CLASSIFIERS = {
    "fast": ["Organika/sdxl-detector"],
    "max": ["Organika/sdxl-detector", "umm-maybe/AI-image-detector"],
}
AUDIO_CLASSIFIERS = ["MelodyMachine/Deepfake-audio-detection-V2", "mo-thecreator/Deepfake-audio-detection"]
AUDIO_SR = 16_000
AUDIO_WINDOW_S = 4.0
AUDIO_HOP_S = {"fast": 4.0, "max": 2.0}
AUDIO_MAX_WINDOWS = {"fast": 8, "max": 16}

# Cap embedded image ViT scans to at most 4 images in Max Accuracy Mode (3 in Fast Mode)
EMBEDDED_IMAGE_LIMIT = {"fast": 3, "max": 4}

# --------------------------------------------------------------------------------------- memory
RAM_RESERVE_GB = float(os.environ.get("RAM_RESERVE_GB", "1.0"))
LM_TOPK = 256
