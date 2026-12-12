"""Download all models required by the upgraded backend (weights in safetensors when available)."""
import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")  # no duplicate chunk cache (disk is tight)

from huggingface_hub import snapshot_download

COMMON = ["*.json", "*.txt", "tokenizer*", "vocab*", "merges.txt", "*.model", "spm*"]
JOBS = [
    ("fakespot-ai/roberta-base-ai-text-detection-v1", COMMON + ["model.safetensors"]),
    ("umm-maybe/AI-image-detector", COMMON + ["pytorch_model.bin"]),
    ("Organika/sdxl-detector", ["config.json", "preprocessor_config.json", "model.safetensors"]),
    ("MelodyMachine/Deepfake-audio-detection-V2", COMMON + ["model.safetensors"]),
    ("Qwen/Qwen2.5-0.5B", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-0.5B-Instruct", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-Coder-0.5B", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-Coder-0.5B-Instruct", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-1.5B", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-1.5B-Instruct", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-Coder-1.5B", COMMON + ["*.safetensors"]),
    ("Qwen/Qwen2.5-Coder-1.5B-Instruct", COMMON + ["*.safetensors"]),
]
only = set(sys.argv[1:])
for repo, patterns in JOBS:
    if only and repo not in only:
        continue
    for attempt in range(1, 8):
        try:
            t0 = time.time()
            path = snapshot_download(repo, allow_patterns=patterns)
            print(f"[OK] {repo} in {time.time() - t0:.0f}s -> {path}", flush=True)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[retry {attempt}] {repo}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            time.sleep(5 * attempt)
    else:
        print(f"[FAIL] {repo}", flush=True)
print("DOWNLOADS FINISHED", flush=True)
