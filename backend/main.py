"""Multimodal AI Forensics & Transparency – Local FastAPI Backend (`http://127.0.0.1:8000`)."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from typing import Dict, Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import psutil
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import ocr_engine
from analyzers import (
    audio_forensics,
    code_forensics,
    document_forensics,
    image_forensics,
    text_forensics,
    video_forensics,
)
from core import config, github_forensics
from core.i18n import BADGES, MODE_NAMES, STAGES, error_payload
from core.model_manager import AnalysisTimeoutError, CancelledError, ModelLoadError, manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

app = FastAPI(title="AI Forensics & Transparency (Local)", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=r"^(chrome-extension|moz-extension)://.*$",
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)


# ------------------------------------------------------------------------------ job registry
class Job:
    def __init__(self, kind: str, mode: str) -> None:
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.mode = mode
        self.status = "queued"
        self.done = 0
        self.total = 0
        self.created = time.time()
        self.work_started: Optional[float] = None
        self.result: Optional[dict] = None
        self.error: Optional[dict] = None
        self.cancel_flag = False

    def progress(self, done: int, total: int, stage: str) -> None:
        self.status = stage
        self.done, self.total = done, total
        if stage not in ("queued", "loading_models") and self.work_started is None:
            self.work_started = time.time()

    def to_dict(self) -> dict:
        now = time.time()
        eta = None
        if self.done > 0 and self.total > self.done and self.work_started:
            per = (now - self.work_started) / self.done
            eta = round(per * (self.total - self.done), 1)
        return {
            "job_id": self.id,
            "kind": self.kind,
            "mode": self.mode,
            "status": self.status,
            "stage_label": STAGES.get(self.status, STAGES["scanning"]),
            "done": self.done,
            "total": self.total,
            "percent": round(100.0 * self.done / self.total, 1) if self.total else 0.0,
            "elapsed_seconds": round(now - self.created, 1),
            "eta_seconds": eta,
            "result": self.result,
            "error": self.error,
        }


JOBS: Dict[str, Job] = {}
_jobs_lock = threading.Lock()


def _cleanup_jobs() -> None:
    cutoff = time.time() - 3600
    with _jobs_lock:
        for jid in [j for j, job in JOBS.items() if job.created < cutoff]:
            JOBS.pop(jid, None)


def _exc_to_http(exc: BaseException) -> tuple[int, dict]:
    if isinstance(exc, CancelledError):
        return 499, error_payload("cancelled")
    if isinstance(exc, AnalysisTimeoutError):
        return 504, error_payload("timeout", str(exc)[:240])
    if isinstance(exc, ModelLoadError):
        return 503, error_payload("model_load_failed", str(exc)[:360])
    if isinstance(exc, ValueError):
        msg = str(exc)
        if msg.startswith("video_too_large"):
            return 413, error_payload("video_too_large")
        for key in (
            "empty_input", "unsupported_file", "invalid_document",
            "invalid_image", "invalid_audio", "invalid_video", "too_large",
            "invalid_github_url", "github_not_found", "github_rate_limit", "github_unreachable",
        ):
            if msg.startswith(key):
                status_map = {
                    "empty_input": 422,
                    "github_not_found": 404,
                    "github_rate_limit": 429,
                    "github_unreachable": 502,
                }
                return status_map.get(key, 400), error_payload(key, msg[:240])
        if "mode must be" in msg:
            return 400, error_payload("bad_mode", msg)
    log.exception("Analysis failed")
    return 500, error_payload("unknown", f"{type(exc).__name__}: {exc}"[:360])


def _execute(kind: str, mode: str, async_mode: bool, fn):
    if async_mode:
        _cleanup_jobs()
        job = Job(kind, mode)
        with _jobs_lock:
            JOBS[job.id] = job

        def runner() -> None:
            try:
                job.result = fn(job)
                job.status = "done"
                job.done = job.total or job.done or 1
                job.total = job.total or job.done
            except CancelledError:
                job.status, job.error = "cancelled", error_payload("cancelled")
            except BaseException as exc:  # noqa: BLE001
                job.status, job.error = "error", _exc_to_http(exc)[1]

        threading.Thread(target=runner, name=f"job-{job.id[:6]}", daemon=True).start()
        return job.to_dict()

    try:
        return fn(None)
    except BaseException as exc:  # noqa: BLE001
        status, payload = _exc_to_http(exc)
        raise HTTPException(status, detail=payload)


def _norm_mode(mode: str) -> str:
    try:
        return config.normalize_mode(mode)
    except ValueError as exc:
        raise HTTPException(400, detail=error_payload("bad_mode", str(exc)))


# ------------------------------------------------------------------------------ schemas
class TextRequest(BaseModel):
    text: str = Field(..., description="Raw text to analyze")
    mode: str = config.DEFAULT_MODE
    async_mode: bool = False


class CodeRequest(BaseModel):
    code: str
    mode: str = config.DEFAULT_MODE
    language: Optional[str] = None
    filename: str = ""
    async_mode: bool = False


class GitHubRequest(BaseModel):
    repo_url: str
    github_token: Optional[str] = None
    mode: str = config.DEFAULT_MODE
    async_mode: bool = False


class TabSwitchRequest(BaseModel):
    tab: str


# ------------------------------------------------------------------------------ endpoints
@app.get("/health")
def health() -> dict:
    import torch

    vm = psutil.virtual_memory()
    return {
        "status": "ok",
        "version": app.version,
        "loaded_model": manager.resident_info,
        "ram_available_gb": round(vm.available / 1e9, 2),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "cuda": torch.cuda.is_available(),
        "default_mode": config.DEFAULT_MODE,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
    }


@app.get("/modes")
def modes() -> dict:
    return {
        "default": config.DEFAULT_MODE,
        "modes": {
            "fast": {
                "name": MODE_NAMES["fast"],
                "badge": BADGES["fast"],
                "code_models": [config.CODE_LM["fast"].observer, config.CODE_LM["fast"].performer],
                "text_classifier": config.TEXT_CLASSIFIER,
                "image_classifiers": config.IMAGE_CLASSIFIERS["fast"],
                "audio_classifiers": [config.AUDIO_CLASSIFIERS[0]],
            },
            "max": {
                "name": MODE_NAMES["max"],
                "badge": BADGES["max"],
                "code_models": [config.CODE_LM["max"].observer, config.CODE_LM["max"].performer],
                "text_models": [config.TEXT_LM["max"].observer, config.TEXT_LM["max"].performer],
                "image_classifiers": config.IMAGE_CLASSIFIERS["max"],
                "audio_classifiers": config.AUDIO_CLASSIFIERS,
            },
        },
    }


@app.get("/code/languages")
def code_languages() -> dict:
    return {
        "languages": [
            {"key": k, "name": v["name"], "extensions": v["ext"]}
            for k, v in code_forensics.SUPPORTED_LANGUAGES.items()
        ]
    }


@app.post("/models/unload")
def unload_models() -> dict:
    with manager.inference_lock:
        manager.release_all()
    return {"unloaded": True}


@app.post("/tab/switch")
def switch_tab(req: TabSwitchRequest) -> dict:
    return manager.notify_tab_switch(req.tab)


@app.post("/analyze/text")
def analyze_text_endpoint(req: TextRequest):
    m = _norm_mode(req.mode)
    if len(req.text) > config.MAX_TEXT_CHARS:
        raise HTTPException(413, detail=error_payload("too_large"))
    return _execute(
        "text",
        m,
        req.async_mode,
        lambda job: text_forensics.analyze_text(
            req.text,
            mode=m,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/document")
async def analyze_document_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(config.DEFAULT_MODE),
    async_mode: bool = Form(False),
):
    m = _norm_mode(mode)
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail=error_payload("too_large"))
    fname = file.filename or "document.pdf"
    return await run_in_threadpool(
        _execute,
        "document",
        m,
        async_mode,
        lambda job: document_forensics.analyze_document(
            data,
            filename=fname,
            mode=m,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/pdf")
async def analyze_pdf_compat(
    file: UploadFile = File(...),
    mode: str = Form(config.DEFAULT_MODE),
    async_mode: bool = Form(False),
):
    """Backwards-compatible alias forwarding to `/analyze/document`."""
    return await analyze_document_endpoint(file=file, mode=mode, async_mode=async_mode)


@app.post("/analyze/code")
def analyze_code_endpoint(req: CodeRequest):
    m = _norm_mode(req.mode)
    if len(req.code) > config.MAX_TEXT_CHARS:
        raise HTTPException(413, detail=error_payload("too_large"))
    return _execute(
        "code",
        m,
        req.async_mode,
        lambda job: code_forensics.analyze_code(
            req.code,
            mode=m,
            language=req.language,
            filename=req.filename,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/github")
def analyze_github_endpoint(
    req: GitHubRequest,
    x_github_token: Optional[str] = Header(default=None),
):
    m = _norm_mode(req.mode)
    tok = (req.github_token or x_github_token or "").strip() or None
    return _execute(
        "github",
        m,
        req.async_mode,
        lambda job: github_forensics.analyze_github_repo(
            req.repo_url,
            github_token=tok,
            mode=m,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/image")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(config.DEFAULT_MODE),
    async_mode: bool = Form(False),
    enable_vlm: bool = Form(False),
    gemini_api_key: Optional[str] = Form(None),
    lang: str = Form("tr"),
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    m = _norm_mode(mode)
    data = await file.read()
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, detail=error_payload("too_large"))
    fname = file.filename or "image.png"
    eff_key = (gemini_api_key or x_gemini_api_key or "").strip() or None
    return await run_in_threadpool(
        _execute,
        "image",
        m,
        async_mode,
        lambda job: image_forensics.analyze_image(
            data,
            filename=fname,
            mode=m,
            enable_vlm=enable_vlm,
            gemini_api_key=eff_key,
            lang=lang,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/audio")
async def analyze_audio_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(config.DEFAULT_MODE),
    async_mode: bool = Form(False),
):
    m = _norm_mode(mode)
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail=error_payload("too_large"))
    fname = file.filename or "audio.wav"
    return await run_in_threadpool(
        _execute,
        "audio",
        m,
        async_mode,
        lambda job: audio_forensics.analyze_audio(
            data,
            filename=fname,
            mode=m,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/analyze/video")
async def analyze_video_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(config.DEFAULT_MODE),
    async_mode: bool = Form(False),
    enable_vlm: bool = Form(False),
    gemini_api_key: Optional[str] = Form(None),
    lang: str = Form("tr"),
    x_gemini_api_key: Optional[str] = Header(default=None),
):
    m = _norm_mode(mode)
    data = await file.read()
    if len(data) > config.MAX_VIDEO_BYTES:
        raise HTTPException(413, detail=error_payload("video_too_large"))
    fname = file.filename or "video.mp4"
    eff_key = (gemini_api_key or x_gemini_api_key or "").strip() or None
    return await run_in_threadpool(
        _execute,
        "video",
        m,
        async_mode,
        lambda job: video_forensics.analyze_video(
            data,
            filename=fname,
            mode=m,
            enable_vlm=enable_vlm,
            gemini_api_key=eff_key,
            lang=lang,
            progress=job.progress if job else None,
            cancelled=(lambda: job.cancel_flag) if job else None,
        ),
    )


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, detail=error_payload("too_large"))
    try:
        return ocr_engine.run_ocr(data)
    except ocr_engine.OCRUnavailable as exc:
        raise HTTPException(503, detail=error_payload("ocr_unavailable", str(exc)))
    except ValueError as exc:
        raise HTTPException(400, detail=error_payload("invalid_image", str(exc)[:200]))


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, detail=error_payload("unknown", "job not found"))
    return job.to_dict()


@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, detail=error_payload("unknown", "job not found"))
    job.cancel_flag = True
    if job.status not in ("done", "error"):
        job.status = "cancelled"
    return {"job_id": job_id, "cancel_requested": True}


if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="info")
