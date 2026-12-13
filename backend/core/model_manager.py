"""Memory-safe, single-slot lazy-loading Model Manager + two-pass Dual-LM Forensics engine.

Strict Hardware & Speed Rules Enforced:
- NEVER uses `torch.bfloat16` on CPU (emulated bfloat16 on CPU is 10-20x slower).
  CPU ALWAYS uses native AVX2 `torch.float32`. `bfloat16`/`float16` is ONLY used when `torch.cuda.is_available()` is True.
- Uses `low_cpu_mem_usage=True` on every model load.
- NEVER keeps multiple models loaded simultaneously: evicts any resident model BEFORE loading a new one,
  and frees models (`del model; gc.collect(); torch.cuda.empty_cache()`) after each analysis or tab switch.
- Prints live per-window progress (`Window 1/5...`) in the backend terminal and enforces a 120s timeout guard.
"""
from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import psutil
import torch
import transformers
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from core import calibration, config
from core.config import LMPair

log = logging.getLogger("core.model_manager")

try:
    _phys_cores = psutil.cpu_count(logical=False) or 4
    torch.set_num_threads(max(4, _phys_cores))
except Exception:
    pass

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]


class ModelLoadError(RuntimeError):
    pass


class CancelledError(RuntimeError):
    pass


class AnalysisTimeoutError(TimeoutError):
    pass


def check_deadline(deadline: Optional[float], cancelled: Optional[CancelCb] = None) -> None:
    if cancelled and cancelled():
        raise CancelledError()
    if deadline is not None and time.time() > deadline:
        raise AnalysisTimeoutError(f"Analysis exceeded {config.ANALYSIS_TIMEOUT_SECONDS:.0f}s timeout guard")


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    try:
        major, minor = (int(p) for p in transformers.__version__.split(".")[:2])
    except Exception:
        major, minor = 4, 0
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def free_memory() -> None:
    """Force immediate Python + PyTorch allocator cleanup."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def select_device_and_dtype(approx_params_m: int = 500) -> Tuple[str, torch.dtype]:
    """Select `cuda` (`bfloat16`/`float16`) ONLY when GPU CUDA is available; ALWAYS `torch.float32` on CPU."""
    if torch.cuda.is_available():
        try:
            free_vram = torch.cuda.mem_get_info()[0]
            bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            gpu_dtype = torch.bfloat16 if bf16_ok else torch.float16
            if approx_params_m * 1e6 * 2.4 + 400e6 <= free_vram:
                return "cuda", gpu_dtype
        except Exception:
            pass
    # NEVER use torch.bfloat16 on CPU! Native AVX2 float32 is 10-20x faster.
    return "cpu", torch.float32


def _from_pretrained(cls, repo_id: str, **kwargs):
    try:
        return cls.from_pretrained(repo_id, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(repo_id, **kwargs)


@dataclass
class ResidentModel:
    slot_key: str
    repo_id: str
    kind: str
    device: str
    dtype: str
    processor: object
    model: torch.nn.Module
    loaded_at: float


class ModelManager:
    """Strict single-slot LRU=1 manager with explicit post-analysis memory release."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.inference_lock = threading.RLock()
        self._resident: Optional[ResidentModel] = None
        self._active_tab: Optional[str] = None

    @property
    def resident_info(self) -> Optional[dict]:
        r = self._resident
        if r is None:
            return None
        return {
            "repo_id": r.repo_id,
            "kind": r.kind,
            "device": r.device,
            "dtype": r.dtype,
        }

    def release_all(self) -> None:
        """Immediately delete resident model references and reclaim RAM/VRAM."""
        with self._lock:
            if self._resident is not None:
                log.info("Unloading model %s (%s)", self._resident.repo_id, self._resident.kind)
                try:
                    del self._resident.model
                    del self._resident.processor
                except Exception:
                    pass
                self._resident = None
            free_memory()

    def notify_tab_switch(self, tab: str) -> dict:
        """Free unused resident models on tab switch; never interrupt an active inference pass."""
        if not self.inference_lock.acquire(blocking=False):
            return {"tab": tab, "released": False, "busy": True}
        try:
            with self._lock:
                changed = self._active_tab is not None and self._active_tab != tab
                self._active_tab = tab
                if changed and self._resident is not None:
                    self.release_all()
                    return {"tab": tab, "released": True}
                return {"tab": tab, "released": False}
        finally:
            self.inference_lock.release()

    def load_tokenizer(self, repo_id: str):
        tok = _from_pretrained(AutoTokenizer, repo_id)
        tok.model_max_length = 10**9
        return tok

    def _load_into_slot(
        self,
        slot_key: str,
        repo_id: str,
        kind: str,
        approx_params_m: int,
        loader_fn,
    ) -> ResidentModel:
        with self._lock:
            if self._resident is not None and self._resident.slot_key == slot_key:
                return self._resident
            self.release_all()
            device, dtype = select_device_and_dtype(approx_params_m)
            log.info("Loading %s [%s] on %s (%s)", repo_id, kind, device, dtype)
            try:
                processor, model = loader_fn(device, dtype)
            except (MemoryError, RuntimeError, OSError) as exc:
                free_memory()
                raise ModelLoadError(f"{repo_id}: {exc}") from exc

            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            if device != "cpu":
                model.to(device)
            res = ResidentModel(
                slot_key=slot_key,
                repo_id=repo_id,
                kind=kind,
                device=device,
                dtype=str(dtype).replace("torch.", ""),
                processor=processor,
                model=model,
                loaded_at=time.time(),
            )
            self._resident = res
            return res

    def get_causal_lm(self, repo_id: str, approx_params_m: int = 500) -> ResidentModel:
        def _loader(_device: str, dtype: torch.dtype):
            tok = self.load_tokenizer(repo_id)
            mdl = _from_pretrained(
                AutoModelForCausalLM,
                repo_id,
                low_cpu_mem_usage=True,
                **_dtype_kwarg(dtype),
            )
            return tok, mdl

        return self._load_into_slot(f"lm:{repo_id}", repo_id, "causal_lm", approx_params_m, _loader)

    def get_seq_classifier(self, repo_id: str) -> ResidentModel:
        def _loader(_device: str, dtype: torch.dtype):
            tok = _from_pretrained(AutoTokenizer, repo_id)
            mdl = _from_pretrained(
                AutoModelForSequenceClassification,
                repo_id,
                low_cpu_mem_usage=True,
                **_dtype_kwarg(dtype),
            )
            return tok, mdl

        return self._load_into_slot(f"seq:{repo_id}", repo_id, "seq_classifier", 130, _loader)

    def get_image_classifier(self, repo_id: str) -> ResidentModel:
        def _loader(_device: str, dtype: torch.dtype):
            proc = _from_pretrained(AutoImageProcessor, repo_id)
            mdl = _from_pretrained(
                AutoModelForImageClassification,
                repo_id,
                low_cpu_mem_usage=True,
                **_dtype_kwarg(dtype),
            )
            return proc, mdl

        return self._load_into_slot(f"img:{repo_id}", repo_id, "image_classifier", 100, _loader)

    def get_audio_classifier(self, repo_id: str) -> ResidentModel:
        def _loader(_device: str, dtype: torch.dtype):
            fe = _from_pretrained(AutoFeatureExtractor, repo_id)
            mdl = _from_pretrained(
                AutoModelForAudioClassification,
                repo_id,
                low_cpu_mem_usage=True,
                **_dtype_kwarg(dtype),
            )
            return fe, mdl

        return self._load_into_slot(f"aud:{repo_id}", repo_id, "audio_classifier", 100, _loader)


manager = ModelManager()


# ----------------------------------------------------------------------------- representative windowing
def build_token_windows(
    n_tokens: int,
    window: int,
    stride: Optional[int],
    max_windows: Optional[int] = 5,
) -> Tuple[List[Tuple[int, int]], int, bool]:
    """Build sliding windows and evenly sample up to `max_windows` (intro, middle, conclusion)."""
    if n_tokens <= window:
        return [(0, n_tokens)], 1, False
    step = stride or window
    wins = [(s, s + window) for s in range(0, n_tokens - window + 1, step)]
    if wins[-1][1] < n_tokens:
        tail = n_tokens - wins[-1][1]
        if stride is None and tail >= 24:
            wins.append((wins[-1][1], n_tokens))
        else:
            wins.append((n_tokens - window, n_tokens))
    total_possible = len(wins)
    sampled = False
    if max_windows is not None and total_possible > max_windows:
        idx = np.unique(np.round(np.linspace(0, total_possible - 1, max_windows)).astype(int))
        wins = [wins[int(i)] for i in idx]
        sampled = True
    return wins, total_possible, sampled


PROSE_ASSISTANT_PREFIX = (
    "<|im_start|>system\nYou are a helpful, clear, and articulate AI assistant.<|im_end|>\n"
    "<|im_start|>user\nPlease write a clear, well-structured text on this topic.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


# ----------------------------------------------------------------------------- two-pass Dual-LM forensics
@torch.inference_mode()
def run_dual_lm_forensics(
    text: str,
    pair: LMPair,
    approx_params_m: int = 500,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
    deadline: Optional[float] = None,
    release_after: bool = True,
    domain_key_override: Optional[str] = None,
    use_assistant_prefix: Optional[bool] = None,
) -> dict:
    """Compute Binoculars + Fast-DetectGPT Curvature + Top-5 Hit Rate & Mean Log-Rank in native float32 (CPU)."""
    t0 = time.time()
    if deadline is None:
        deadline = t0 + config.ANALYSIS_TIMEOUT_SECONDS
    topk = config.LM_TOPK
    cal_key = domain_key_override or pair.key
    chat_cond = pair.key.startswith("text") if use_assistant_prefix is None else bool(use_assistant_prefix)

    with manager.inference_lock:
        try:
            check_deadline(deadline, cancelled)
            if progress:
                progress(0, 2, "loading_models")
            tok = manager.load_tokenizer(pair.observer)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
            pref_ids: List[int] = tok(PROSE_ASSISTANT_PREFIX, add_special_tokens=False)["input_ids"] if chat_cond else []
            pref_len = len(pref_ids)
            ids: List[int] = enc["input_ids"]
            offsets: List[Tuple[int, int]] = enc["offset_mapping"]
            n_tokens = len(ids)
            if n_tokens < 4:
                return {
                    "n_tokens": n_tokens,
                    "offsets": offsets,
                    "insufficient_tokens": True,
                }

            windows, total_possible_windows, sampled = build_token_windows(
                n_tokens, pair.window, pair.stride, pair.max_windows
            )
            n_win = len(windows)
            total_steps = 2 * n_win
            obs_short = pair.observer.split("/")[-1]
            perf_short = pair.performer.split("/")[-1]

            # ---- PASS 1: Observer -------------------------------------------------------
            check_deadline(deadline, cancelled)
            obs_res = manager.get_causal_lm(pair.observer, approx_params_m)
            obs_device = obs_res.device

            win_obs_nll: List[np.ndarray] = []
            win_obs_topk_idx: List[np.ndarray] = []
            win_obs_topk_p: List[np.ndarray] = []

            for wi, (s, e) in enumerate(windows):
                check_deadline(deadline, cancelled)
                log.info("[%s] Observer Window %d/%d (tokens %d..%d)...", obs_short, wi + 1, n_win, s, e)
                if progress:
                    progress(wi, total_steps, "observer_pass")
                x = torch.tensor([ids[s:e]], dtype=torch.long, device=obs_device)
                logits = obs_res.model(x).logits[0, :-1].float()
                labels = x[0, 1:]
                logp = torch.log_softmax(logits, dim=-1)
                nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                tk_lp, tk_i = torch.topk(logp, k=min(topk, logp.shape[-1]), dim=-1)

                win_obs_nll.append(nll.cpu().numpy().astype(np.float32))
                win_obs_topk_idx.append(tk_i.cpu().numpy().astype(np.int32))
                win_obs_topk_p.append(tk_lp.exp().cpu().numpy().astype(np.float32))
                del x, logits, labels, logp, nll, tk_lp, tk_i

            # Free Observer BEFORE loading Performer
            manager.release_all()

            # ---- PASS 2: Performer ------------------------------------------------------
            check_deadline(deadline, cancelled)
            perf_res = manager.get_causal_lm(pair.performer, approx_params_m)
            perf_device = perf_res.device
            perf_dtype = perf_res.dtype

            sum_obs_nll = np.zeros(n_tokens, dtype=np.float64)
            sum_xppl = np.zeros(n_tokens, dtype=np.float64)
            sum_perf_lp = np.zeros(n_tokens, dtype=np.float64)
            sum_mu = np.zeros(n_tokens, dtype=np.float64)
            sum_var = np.zeros(n_tokens, dtype=np.float64)
            sum_top5 = np.zeros(n_tokens, dtype=np.float64)
            sum_log_rank = np.zeros(n_tokens, dtype=np.float64)
            cnt = np.zeros(n_tokens, dtype=np.float64)

            window_reports: List[dict] = []

            for wi, (s, e) in enumerate(windows):
                check_deadline(deadline, cancelled)
                log.info("[%s] Performer Window %d/%d (tokens %d..%d)...", perf_short, wi + 1, n_win, s, e)
                if progress:
                    progress(n_win + wi, total_steps, "performer_pass")
                win_ids = ids[s:e]
                if pref_len > 0:
                    x = torch.tensor([pref_ids + win_ids], dtype=torch.long, device=perf_device)
                    logits = perf_res.model(x).logits[0, pref_len : pref_len + len(win_ids) - 1].float()
                    labels = torch.tensor(win_ids[1:], dtype=torch.long, device=perf_device)
                else:
                    x = torch.tensor([win_ids], dtype=torch.long, device=perf_device)
                    logits = perf_res.model(x).logits[0, :-1].float()
                    labels = x[0, 1:]

                logp = torch.log_softmax(logits, dim=-1)
                true_lp = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

                true_logit = logits.gather(-1, labels.unsqueeze(-1))
                higher = (logits > true_logit).sum(dim=-1)
                rank = higher + 1
                top5 = (rank <= 5).float()
                log_rank = torch.log(rank.float())

                tk_i_t = torch.from_numpy(win_obs_topk_idx[wi]).to(device=perf_device, dtype=torch.long)
                tk_p_t = torch.from_numpy(win_obs_topk_p[wi]).to(device=perf_device, dtype=torch.float32)
                gathered_lp = logp.gather(-1, tk_i_t)
                rem_mass = torch.clamp(1.0 - tk_p_t.sum(dim=-1), min=0.0)
                tail_lp = gathered_lp[:, -1] - 1.0

                mu = (tk_p_t * gathered_lp).sum(dim=-1) + rem_mass * tail_lp
                second_moment = (tk_p_t * (gathered_lp * gathered_lp)).sum(dim=-1) + rem_mass * (tail_lp * tail_lp)
                var = torch.clamp(second_moment - mu * mu, min=1e-5)
                xppl = -mu

                w_obs_nll = win_obs_nll[wi].astype(np.float64)
                w_xppl = xppl.cpu().numpy().astype(np.float64)
                w_lp = true_lp.cpu().numpy().astype(np.float64)
                w_mu = mu.cpu().numpy().astype(np.float64)
                w_var = var.cpu().numpy().astype(np.float64)
                w_top5 = top5.cpu().numpy().astype(np.float64)
                w_lrank = log_rank.cpu().numpy().astype(np.float64)

                sum_obs_nll[s + 1 : e] += w_obs_nll
                sum_xppl[s + 1 : e] += w_xppl
                sum_perf_lp[s + 1 : e] += w_lp
                sum_mu[s + 1 : e] += w_mu
                sum_var[s + 1 : e] += w_var
                sum_top5[s + 1 : e] += w_top5
                sum_log_rank[s + 1 : e] += w_lrank
                cnt[s + 1 : e] += 1.0

                w_n_eval = max(1, len(w_lp))
                w_bino = float(w_obs_nll.mean() / max(1e-6, w_xppl.mean()))
                w_raw_curv = float((w_lp - w_mu).sum() / math.sqrt(max(1e-6, float(w_var.sum()))))
                w_curv = w_raw_curv * math.sqrt(100.0 / w_n_eval) if chat_cond else w_raw_curv
                w_po = float((-w_lp).mean() / max(1e-6, w_obs_nll.mean())) if chat_cond else None
                w_mlr = float(w_lrank.mean())
                w_t5 = float(w_top5.mean())
                w_cal = calibration.calibrate_dual_lm_signals(
                    cal_key, w_bino, w_curv, w_mlr, w_t5, po_nll_ratio=w_po
                )

                c0, c1 = offsets[s][0], offsets[e - 1][1]
                window_reports.append({
                    "index": wi + 1,
                    "token_start": s,
                    "token_end": e,
                    "tokens": e - s,
                    "char_start": c0,
                    "char_end": c1,
                    "char_mid": (c0 + c1) * 0.5,
                    "binoculars_ratio": round(w_bino, 4),
                    "curvature_d": round(w_curv, 3),
                    "top5_hit_rate": round(w_t5, 4),
                    "mean_log_rank": round(w_mlr, 4),
                    "neural_ai_pct": w_cal["neural_score"],
                })
                del x, logits, labels, logp, true_lp, higher, rank, tk_i_t, tk_p_t, gathered_lp, mu, second_moment, var, xppl

            if progress:
                progress(total_steps, total_steps, "finalizing")

            seen = cnt > 0
            obs_nll_tok = np.zeros(n_tokens, dtype=np.float64)
            xppl_tok = np.zeros(n_tokens, dtype=np.float64)
            lp_tok = np.zeros(n_tokens, dtype=np.float64)
            mu_tok = np.zeros(n_tokens, dtype=np.float64)
            var_tok = np.ones(n_tokens, dtype=np.float64)
            top5_tok = np.zeros(n_tokens, dtype=np.float64)
            lrank_tok = np.zeros(n_tokens, dtype=np.float64)

            obs_nll_tok[seen] = sum_obs_nll[seen] / cnt[seen]
            xppl_tok[seen] = sum_xppl[seen] / cnt[seen]
            lp_tok[seen] = sum_perf_lp[seen] / cnt[seen]
            mu_tok[seen] = sum_mu[seen] / cnt[seen]
            var_tok[seen] = sum_var[seen] / cnt[seen]
            top5_tok[seen] = sum_top5[seen] / cnt[seen]
            lrank_tok[seen] = sum_log_rank[seen] / cnt[seen]

            n_seen_toks = max(1, int(seen.sum()))
            mean_obs_nll = float(obs_nll_tok[seen].mean())
            mean_perf_nll = float((-lp_tok[seen]).mean())
            mean_xppl = float(xppl_tok[seen].mean())
            binoculars_ratio = mean_obs_nll / max(1e-6, mean_xppl)
            raw_curvature_d = float((lp_tok[seen] - mu_tok[seen]).sum() / math.sqrt(max(1e-6, float(var_tok[seen].sum()))))
            curvature_d = raw_curvature_d * math.sqrt(100.0 / n_seen_toks) if chat_cond else raw_curvature_d
            po_nll_ratio = (mean_perf_nll / max(1e-6, mean_obs_nll)) if chat_cond else None
            top5_hit_rate = float(top5_tok[seen].mean())
            mean_log_rank = float(lrank_tok[seen].mean())

            cal = calibration.calibrate_dual_lm_signals(
                cal_key, binoculars_ratio, curvature_d, mean_log_rank, top5_hit_rate, po_nll_ratio=po_nll_ratio
            )

            tok_ai = np.full(n_tokens, cal["neural_score"] / 100.0, dtype=np.float64)
            tok_ai[seen] = calibration.token_ai_likelihoods(
                cal_key,
                obs_nll_tok[seen],
                xppl_tok[seen],
                lp_tok[seen],
                mu_tok[seen],
                var_tok[seen],
            )

            elapsed = round(time.time() - t0, 2)
            log.info(
                "Dual-LM finished in %.2fs (%d/%d windows, dtype=%s, profile=%s): bino=%.4f d=%+.2f neural=%.1f%%",
                elapsed, n_win, total_possible_windows, perf_dtype, cal_key, binoculars_ratio, curvature_d, cal["neural_score"],
            )

            sig_payload = {
                "binoculars_ratio": round(binoculars_ratio, 4),
                "observer_log_ppl": round(mean_obs_nll, 4),
                "performer_log_ppl": round(mean_perf_nll, 4),
                "cross_log_ppl": round(mean_xppl, 4),
                "fast_detectgpt_curvature_d": round(curvature_d, 4),
                "top5_token_hit_rate": round(top5_hit_rate, 4),
                "mean_log_rank": round(mean_log_rank, 4),
            }
            if po_nll_ratio is not None:
                sig_payload["rlhf_nll_ratio"] = round(po_nll_ratio, 4)

            return {
                "n_tokens": n_tokens,
                "analyzed_tokens": int(seen.sum()),
                "offsets": offsets,
                "sampled": sampled,
                "total_windows": total_possible_windows,
                "analyzed_windows": n_win,
                "windows": window_reports,
                "token_ai_likelihood": tok_ai,
                "token_seen": seen,
                "signals": sig_payload,
                "calibration": cal,
                "models": {
                    "observer": pair.observer,
                    "performer": pair.performer,
                    "device": perf_device if obs_device == perf_device else f"{obs_device}/{perf_device}",
                    "dtype": perf_dtype,
                },
                "elapsed_seconds": elapsed,
            }
        finally:
            if release_after:
                manager.release_all()
