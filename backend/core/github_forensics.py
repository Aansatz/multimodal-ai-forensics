"""GitHub Repository & Commit History Forensics (`backend/core/github_forensics.py`).

Analyzes a public GitHub repository (`https://github.com/owner/repo`) across two orthogonal layers:
  1) Commit Process Forensics (latest <= 20 commits via GitHub REST API):
     - Massive Single-Shot Code Dumps (>= 250 additions with < 5% deletions)
     - Unnatural Commit Velocity (high lines-per-minute bursts between consecutive commits)
     - Refactoring Deficit (very low overall deletion-to-addition ratio across repo history)
     - AI-Style Commit Messages & Explicit AI Co-Author Signatures
  2) Source-Code Neural Forensics (up to 2 representative source files fetched via raw.githubusercontent.com):
     - Runs the calibrated Code-Binoculars + Fast-DetectGPT Curvature + AST/Stylometry engine (`code_forensics.analyze_code`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import os
import re
import time
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

from analyzers import code_forensics
from core import calibration, config
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import CancelledError, check_deadline

log = logging.getLogger("core.github")

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

_GH_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/.*)?$"
)
_GH_SHORT_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$")

_EXPLICIT_AI_COAUTHOR_RE = re.compile(
    r"(?:co-authored-by:.*(?:claude|anthropic|cursor|copilot|openai|chatgpt|gpt-4|aider|gemini|devin|windsurf|codeium))"
    r"|(?:generated (?:by|with) (?:claude|cursor|chatgpt|copilot|gpt|ai|llm))",
    re.I,
)

_AI_COMMIT_MSG_RE = re.compile(
    r"(?:^(?:feat|chore|refactor|docs|fix)(?:\([^)]+\))?:\s+(?:implement|add|integrate|enhance|streamline|overhaul)\s+"
    r"(?:comprehensive|complete|full-stack|modular|end-to-end|robust|production-ready|unified)\b)"
    r"|(?:\b(?:comprehensive|end-to-end|production-ready|seamless|holistic|full-stack)\s+"
    r"(?:implementation|architecture|pipeline|suite|integration|upgrade)\b)",
    re.I,
)

_PRIMARY_CODE_EXTS = {
    ".py": 1, ".ts": 1, ".tsx": 1, ".js": 1, ".jsx": 1, ".cpp": 1, ".c": 1,
    ".java": 1, ".cs": 1, ".go": 1, ".rs": 1, ".php": 1, ".rb": 1,
    ".hpp": 2, ".h": 2, ".sql": 2, ".sh": 2, ".html": 3, ".css": 3,
}

_SKIP_PATH_PARTS = (
    "node_modules/", "vendor/", "dist/", "build/", ".min.", "package-lock",
    "yarn.lock", "pnpm-lock", "__init__.py", "migrations/",
)


def parse_github_repo(repo_url: str) -> Tuple[str, str]:
    s = (repo_url or "").strip()
    m = _GH_URL_RE.match(s) or _GH_SHORT_RE.match(s)
    if not m:
        raise ValueError("invalid_github_url")
    owner, repo = m.group(1), m.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo or owner.startswith("."):
        raise ValueError("invalid_github_url")
    return owner, repo


def _gh_headers(github_token: Optional[str]) -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Multimodal-AI-Forensics-Local/2.1",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    tok = (github_token or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _parse_iso_ts(iso_str: Optional[str]) -> Optional[float]:
    if not iso_str:
        return None
    try:
        s = iso_str.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
    except Exception:
        return None


def _gh_get_json(url: str, headers: Dict[str, str]) -> Tuple[int, object]:
    try:
        r = requests.get(url, headers=headers, timeout=config.GITHUB_API_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise ValueError(f"github_unreachable: {type(exc).__name__}") from exc

    if r.status_code == 404:
        raise ValueError("github_not_found")
    if r.status_code in (403, 429):
        rem = r.headers.get("X-RateLimit-Remaining", "")
        if rem == "0" or "rate limit" in r.text[:300].lower():
            raise ValueError("github_rate_limit")
        raise ValueError("github_not_found")
    if r.status_code >= 400:
        raise ValueError(f"github_unreachable: HTTP {r.status_code}")
    return r.status_code, r.json()


def _pick_representative_files(candidate_paths: List[str], max_files: int = 2) -> List[str]:
    scored: List[Tuple[int, int, str]] = []
    seen = set()
    for p in candidate_paths:
        if not p or p in seen:
            continue
        seen.add(p)
        low = p.lower()
        if any(skip in low for skip in _SKIP_PATH_PARTS):
            continue
        ext = os.path.splitext(low)[1]
        if ext not in _PRIMARY_CODE_EXTS:
            continue
        tier = _PRIMARY_CODE_EXTS[ext]
        # Slightly prefer core backend/src/app logic over test files
        is_test = 1 if ("test" in os.path.basename(low) or low.startswith("tests/")) else 0
        scored.append((tier, is_test, p))

    scored.sort(key=lambda x: (x[0], x[1], len(x[2])))
    return [p for _, _, p in scored[:max_files]]


def analyze_github_repo(
    repo_url: str,
    github_token: Optional[str] = None,
    mode: str = config.DEFAULT_MODE,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    t0 = time.time()
    deadline = t0 + config.ANALYSIS_TIMEOUT_SECONDS
    owner, repo = parse_github_repo(repo_url)
    headers = _gh_headers(github_token)

    if progress:
        progress(0, 4, "github_commits")

    # 1) Fetch repository metadata
    _, repo_meta = _gh_get_json(f"https://api.github.com/repos/{owner}/{repo}", headers)
    if not isinstance(repo_meta, dict):
        raise ValueError("github_not_found")

    default_branch = str(repo_meta.get("default_branch") or "main")

    # 2) Fetch latest <= 20 commits
    _, commits_list = _gh_get_json(
        f"https://api.github.com/repos/{owner}/{repo}/commits?per_page={config.GITHUB_MAX_COMMITS}",
        headers,
    )
    if not isinstance(commits_list, list):
        commits_list = []

    check_deadline(deadline, cancelled)

    # 3) Fetch per-commit stats concurrently (capped to <=20 lightweight GETs, graceful on rate limit)
    shas = [str(c.get("sha") or "") for c in commits_list[: config.GITHUB_MAX_COMMITS] if c.get("sha")]
    detail_map: Dict[str, dict] = {}
    partial_rate_limit = False

    def _fetch_one(sha: str) -> Tuple[str, Optional[dict], bool]:
        try:
            r = requests.get(
                f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}",
                headers=headers,
                timeout=config.GITHUB_API_TIMEOUT_SECONDS,
            )
            if r.status_code == 200:
                return sha, r.json(), False
            if r.status_code in (403, 429):
                return sha, None, True
        except Exception:
            pass
        return sha, None, False

    if shas:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for sha, data, hit_rl in pool.map(_fetch_one, shas):
                if hit_rl:
                    partial_rate_limit = True
                if isinstance(data, dict):
                    detail_map[sha] = data

    # Assemble chronologically ordered commit records (newest -> oldest in GitHub API)
    commits_parsed: List[dict] = []
    candidate_files: List[str] = []

    for c in commits_list[: config.GITHUB_MAX_COMMITS]:
        sha = str(c.get("sha") or "")
        commit_obj = c.get("commit") or {}
        author_obj = commit_obj.get("author") or {}
        msg = str(commit_obj.get("message") or "").strip()
        date_iso = str(author_obj.get("date") or "")
        ts = _parse_iso_ts(date_iso)

        det = detail_map.get(sha) or {}
        stats = det.get("stats") or {}
        adds = int(stats.get("additions") or 0)
        dels = int(stats.get("deletions") or 0)
        files = det.get("files") or []
        for fobj in files:
            fname = str(fobj.get("filename") or "")
            status = str(fobj.get("status") or "")
            if fname and status != "removed":
                candidate_files.append(fname)

        commits_parsed.append({
            "sha": sha[:7],
            "full_sha": sha,
            "author": str(author_obj.get("name") or (c.get("author") or {}).get("login") or "unknown"),
            "date": date_iso,
            "timestamp": ts,
            "message": msg,
            "headline": msg.splitlines()[0][:140] if msg else "",
            "additions": adds,
            "deletions": dels,
            "has_stats": bool(det),
            "files_changed": len(files),
        })

    # Fallback tree lookup for representative source files if commit stats were rate-limited or empty
    if not _pick_representative_files(candidate_files, max_files=1):
        try:
            r_tree = requests.get(
                f"https://api.github.com/repos/{owner}/{repo}/git/trees/{quote(default_branch)}?recursive=1",
                headers=headers,
                timeout=config.GITHUB_API_TIMEOUT_SECONDS,
            )
            if r_tree.status_code == 200:
                for node in (r_tree.json().get("tree") or []):
                    if node.get("type") == "blob" and int(node.get("size") or 0) <= 60_000:
                        candidate_files.append(str(node.get("path") or ""))
        except Exception:
            pass

    # 4) Compute Commit History Process Anomalies
    total_adds = sum(c["additions"] for c in commits_parsed if c["has_stats"])
    total_dels = sum(c["deletions"] for c in commits_parsed if c["has_stats"])
    stats_commits = sum(1 for c in commits_parsed if c["has_stats"])
    del_add_ratio = (total_dels / float(total_adds)) if total_adds > 0 else 0.0

    single_shot_dumps = 0
    ai_msg_hits = 0
    explicit_coauthor_hits = 0
    velocity_bursts = 0
    max_lpm = 0.0
    suspicious_map: Dict[str, dict] = {}

    def _flag_commit(c_rec: dict, reason_lbl: dict) -> None:
        key = c_rec["full_sha"]
        if key not in suspicious_map:
            suspicious_map[key] = {
                "sha": c_rec["sha"],
                "full_sha": c_rec["full_sha"],
                "author": c_rec["author"],
                "date": c_rec["date"],
                "message": c_rec["headline"],
                "additions": c_rec["additions"],
                "deletions": c_rec["deletions"],
                "files_changed": c_rec["files_changed"],
                "reasons": [],
            }
        suspicious_map[key]["reasons"].append(reason_lbl)

    for c_rec in commits_parsed:
        adds, dels = c_rec["additions"], c_rec["deletions"]
        msg = c_rec["message"]
        low_head = c_rec["headline"].lower()

        # Anomaly 1: Massive Single-Shot Code Dump (>=250 additions with <5% deletions)
        if c_rec["has_stats"] and adds >= 250 and (dels / float(max(1, adds))) < 0.05:
            single_shot_dumps += 1
            del_pct = round(100.0 * dels / float(max(1, adds)), 1)
            _flag_commit(
                c_rec,
                L(
                    f"Tek seferde toplu kod yüklemesi (+{adds} / -{dels}, silme oranı %{del_pct} < %5).",
                    f"Massive single-shot code dump (+{adds} / -{dels}, deletion ratio {del_pct}% < 5%).",
                ),
            )

        # Anomaly 4: AI-Style Commit Messages / Explicit AI Co-Author
        if _EXPLICIT_AI_COAUTHOR_RE.search(msg):
            explicit_coauthor_hits += 1
            _flag_commit(
                c_rec,
                L(
                    "Commit mesajında açık AI asistanı / Co-Authored-By imzası bulundu.",
                    "Explicit AI coding assistant / Co-Authored-By signature in commit message.",
                ),
            )
        elif _AI_COMMIT_MSG_RE.search(msg) or (
            low_head in ("initial commit", "first commit", "init") and adds >= 600 and c_rec["files_changed"] >= 8
        ):
            ai_msg_hits += 1
            _flag_commit(
                c_rec,
                L(
                    "Şablon/LLM tarzı commit açıklaması veya tek adımda tam proje yüklemesi.",
                    "Formulaic LLM-style commit message or full-project single-commit bootstrap.",
                ),
            )

    # Anomaly 2: Unnatural Commit Velocity (chronological oldest -> newest pairs)
    chrono = [c for c in reversed(commits_parsed) if c["timestamp"] is not None and c["has_stats"]]
    for i in range(1, len(chrono)):
        prev_c, cur_c = chrono[i - 1], chrono[i]
        dt_min = (float(cur_c["timestamp"]) - float(prev_c["timestamp"])) / 60.0
        if 0.05 <= dt_min <= 30.0 and cur_c["additions"] >= 140:
            lpm = cur_c["additions"] / max(0.25, dt_min)
            if lpm > max_lpm:
                max_lpm = lpm
            if lpm >= 110.0:
                velocity_bursts += 1
                _flag_commit(
                    cur_c,
                    L(
                        f"Doğal olmayan yazım hızı: {dt_min:.1f} dakikada +{cur_c['additions']} satır (~{lpm:.0f} satır/dk).",
                        f"Unnatural commit velocity: +{cur_c['additions']} lines in {dt_min:.1f} min (~{lpm:.0f} lines/min).",
                    ),
                )

    # Calibrate Process Forensic Score [10..96]
    proc_score = 32.0
    signals: List[dict] = []

    if explicit_coauthor_hits > 0:
        proc_score = max(proc_score, 88.0)
        signals.append(L(
            f"{explicit_coauthor_hits} committe açık AI kodlama asistanı (Co-Authored-By) imzası saptandı.",
            f"Detected explicit AI coding assistant (Co-Authored-By) trailer in {explicit_coauthor_hits} commit(s).",
        ))

    if single_shot_dumps > 0:
        proc_score += min(30.0, 14.0 * single_shot_dumps)
        signals.append(L(
            f"Tek seferde büyük kod yığını (≥250 ekleme, <%5 silme): {single_shot_dumps} commit.",
            f"Massive single-shot code dumps (≥250 additions, <5% deletions): {single_shot_dumps} commit(s).",
        ))
    else:
        signals.append(L(
            "Tek seferde aşırı büyük kod yığını (≥250 satır, <%5 silme) saptanmadı.",
            "No massive single-shot code dumps (≥250 additions with <5% deletions) detected.",
        ))

    if velocity_bursts > 0:
        proc_score += min(22.0, 11.0 * velocity_bursts)
        signals.append(L(
            f"Yüksek commit üretim hızı patlaması: {velocity_bursts} adet (tepe ~{max_lpm:.0f} satır/dk).",
            f"Unnatural commit velocity bursts: {velocity_bursts} detected (peak ~{max_lpm:.0f} lines/min).",
        ))

    # Anomaly 3: Refactoring Deficit
    refactoring_deficit = bool(total_adds >= 300 and del_add_ratio < 0.06 and len(commits_parsed) >= 2)
    if refactoring_deficit:
        proc_score += 14.0
        signals.append(L(
            f"Yeniden düzenleme (refactoring) eksikliği: toplam +{total_adds} eklemeye karşılık yalnızca -{total_dels} silme (oran %{del_add_ratio * 100:.1f}).",
            f"Refactoring deficit: only -{total_dels} deletions across +{total_adds} additions (ratio {del_add_ratio * 100:.1f}%).",
        ))
    elif total_adds > 0:
        if del_add_ratio >= 0.18 and len(commits_parsed) >= 4:
            proc_score -= 10.0
        signals.append(L(
            f"Commit geçmişi silme/ekleme oranı: %{del_add_ratio * 100:.1f} (+{total_adds} / -{total_dels}, {stats_commits} commit).",
            f"Commit history deletion-to-addition ratio: {del_add_ratio * 100:.1f}% (+{total_adds} / -{total_dels} across {stats_commits} commits).",
        ))

    if ai_msg_hits > 0:
        proc_score += min(14.0, 6.0 * ai_msg_hits)
        signals.append(L(
            f"LLM/şablon tarzı commit mesajı örüntüsü: {ai_msg_hits} commit.",
            f"Formulaic AI-style commit message pattern: {ai_msg_hits} commit(s).",
        ))

    proc_score = round(max(10.0, min(96.0, proc_score)), 1)

    # 5) Fetch up to 2 Representative Source Files & Run Code-Binoculars / Fast-DetectGPT
    sample_paths = _pick_representative_files(candidate_files, max_files=config.GITHUB_MAX_SAMPLE_FILES)
    analyzed_files: List[dict] = []
    warnings: List[dict] = []

    if partial_rate_limit:
        warnings.append(warning_payload("github_partial_commits"))

    for idx, rel_path in enumerate(sample_paths):
        check_deadline(deadline, cancelled)
        if progress:
            progress(1 + idx, 1 + len(sample_paths) + 1, "github_code")
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{quote(default_branch)}/{quote(rel_path)}"
        try:
            rf = requests.get(raw_url, timeout=config.GITHUB_API_TIMEOUT_SECONDS)
            if rf.status_code != 200 or not rf.text.strip():
                continue
            snippet = rf.text[:10_000]
            code_rep = code_forensics.analyze_code(
                snippet,
                mode=mode,
                filename=rel_path,
                progress=None,
                cancelled=cancelled,
            )
            if not code_rep.get("low_confidence") and code_rep.get("ai_probability") is not None:
                analyzed_files.append({
                    "path": rel_path,
                    "language": code_rep.get("language_name") or code_rep.get("language"),
                    "lines_of_code": (code_rep.get("metrics") or {}).get("lines_of_code", 0),
                    "ai_probability": code_rep["ai_probability"],
                    "neural_score": code_rep.get("neural_score"),
                    "heuristic_score": code_rep.get("heuristic_score"),
                    "binoculars_ratio": (code_rep.get("signals") or {}).get("binoculars_ratio"),
                    "curvature_d": (code_rep.get("signals") or {}).get("fast_detectgpt_curvature_d"),
                    "verdict": code_rep.get("verdict"),
                })
        except CancelledError:
            raise
        except Exception as exc:
            log.warning("Sample file %s skipped in GitHub forensics: %r", rel_path, exc)

    if progress:
        progress(1, 1, "finalizing")

    reasons: List[dict] = []
    if analyzed_files:
        file_probs = [float(f["ai_probability"]) for f in analyzed_files]
        code_neural_avg = round(sum(file_probs) / len(file_probs), 1)
        # 65% Neural Source-Code Forensics + 35% Commit Process Forensics
        overall_pct = round(0.65 * code_neural_avg + 0.35 * proc_score, 1)
        if explicit_coauthor_hits > 0:
            overall_pct = round(max(overall_pct, 82.0), 1)
        file_summary = ", ".join(f"{os.path.basename(f['path'])}: %{f['ai_probability']}" for f in analyzed_files)
        reasons.append(L(
            f"Temsilî kaynak kod nöral analizi ({len(analyzed_files)} dosya — {file_summary}): ortalama %{code_neural_avg} AI olasılığı.",
            f"Representative source-file neural forensics ({len(analyzed_files)} file(s) — {file_summary}): mean {code_neural_avg}% AI probability.",
        ))
        reasons.append(L(
            f"Birleşik GitHub adli skoru: %65 Kaynak Kod Nöral (%{code_neural_avg}) + %35 Commit Süreç Analizi (%{proc_score}) = %{overall_pct}.",
            f"Unified GitHub forensic score: 65% Source-Code Neural ({code_neural_avg}%) + 35% Commit Process Forensics ({proc_score}%) = {overall_pct}%.",
        ))
    else:
        code_neural_avg = None
        overall_pct = proc_score
        warnings.append(warning_payload("github_no_code_files"))
        reasons.append(L(
            f"Commit geçmişi süreç analizi ({len(commits_parsed)} commit): %{proc_score} AI süreç sinyali.",
            f"Commit history process forensics ({len(commits_parsed)} commits): {proc_score}% AI process signal.",
        ))

    reasons.extend(signals)
    warnings.append(warning_payload("heuristic_only"))

    suspicious_list = list(suspicious_map.values())[:10]
    verdict = calibration.standardized_verdict(overall_pct, low_confidence=(len(commits_parsed) == 0 and not analyzed_files))

    return {
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "low_confidence": len(commits_parsed) == 0 and not analyzed_files,
        "ai_probability": overall_pct,
        "neural_score": code_neural_avg,
        "heuristic_score": proc_score,
        "code_neural_score": code_neural_avg,
        "process_forensic_score": proc_score,
        "verdict": verdict,
        "repo": {
            "full_name": repo_meta.get("full_name") or f"{owner}/{repo}",
            "html_url": repo_meta.get("html_url") or f"https://github.com/{owner}/{repo}",
            "description": repo_meta.get("description") or "",
            "primary_language": repo_meta.get("language") or "—",
            "stars": int(repo_meta.get("stargazers_count") or 0),
            "forks": int(repo_meta.get("forks_count") or 0),
            "default_branch": default_branch,
            "created_at": repo_meta.get("created_at"),
            "pushed_at": repo_meta.get("pushed_at"),
        },
        "commit_metrics": {
            "commits_fetched": len(commits_parsed),
            "commits_with_stats": stats_commits,
            "total_additions": total_adds,
            "total_deletions": total_dels,
            "deletion_to_addition_ratio": round(del_add_ratio, 4),
            "single_shot_dumps": single_shot_dumps,
            "velocity_bursts": velocity_bursts,
            "max_lines_per_minute": round(max_lpm, 1),
            "refactoring_deficit": refactoring_deficit,
            "ai_style_messages": ai_msg_hits,
            "explicit_ai_coauthors": explicit_coauthor_hits,
        },
        "suspicious_commits": suspicious_list,
        "analyzed_files": analyzed_files,
        "signals": signals,
        "reasons": reasons,
        "warnings": warnings,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
