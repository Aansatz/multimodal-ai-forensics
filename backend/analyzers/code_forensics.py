"""Multi-language Neural Code Forensics (`/analyze/code`).

Supports 20 file extensions / languages:
  .py, .cpp, .c, .h, .hpp, .js, .ts, .jsx, .tsx, .java, .cs, .go, .rs,
  .php, .rb, .html, .css, .tex, .sh, .sql

Primary signal (85% weight):
  Dual-LM Qwen2.5-Coder (0.5B in Fast Mode, 1.5B in Max Accuracy Mode):
    1) Code-Binoculars Ratio = log_ppl(observer) / log_xppl(observer, performer)
    2) Fast-DetectGPT Conditional Probability Curvature (d)
    3) Top-5 Token Hit Rate & Mean Log-Rank

Supporting evidence (15% weight):
  Python AST metrics (for Python) + universal multi-language stylometry
  (comment density, JSDoc/Doxygen/docstring blocks, snake_case vs camelCase mixing,
  identifier length & Shannon entropy, LLM boilerplate comment markers).

Also outputs `line_scores`: [{"line": 1, "text": "...", "ai_likelihood": 0.0-1.0}].
"""
from __future__ import annotations

import ast
import io
import math
import re
import tokenize
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from core import calibration, config
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import ModelLoadError, run_dual_lm_forensics

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

SUPPORTED_LANGUAGES: Dict[str, dict] = {
    "python": {"ext": [".py"], "name": "Python"},
    "cpp": {"ext": [".cpp", ".hpp"], "name": "C++"},
    "c": {"ext": [".c", ".h"], "name": "C"},
    "javascript": {"ext": [".js"], "name": "JavaScript"},
    "typescript": {"ext": [".ts"], "name": "TypeScript"},
    "jsx": {"ext": [".jsx"], "name": "JSX (React)"},
    "tsx": {"ext": [".tsx"], "name": "TSX (React)"},
    "java": {"ext": [".java"], "name": "Java"},
    "csharp": {"ext": [".cs"], "name": "C#"},
    "go": {"ext": [".go"], "name": "Go"},
    "rust": {"ext": [".rs"], "name": "Rust"},
    "php": {"ext": [".php"], "name": "PHP"},
    "ruby": {"ext": [".rb"], "name": "Ruby"},
    "html": {"ext": [".html"], "name": "HTML"},
    "css": {"ext": [".css"], "name": "CSS"},
    "latex": {"ext": [".tex"], "name": "LaTeX"},
    "shell": {"ext": [".sh"], "name": "Shell / Bash"},
    "sql": {"ext": [".sql"], "name": "SQL"},
}

EXT_TO_LANG: Dict[str, str] = {
    ext: lang for lang, meta in SUPPORTED_LANGUAGES.items() for ext in meta["ext"]
}
ALIAS_TO_LANG: Dict[str, str] = {
    **{k: k for k in SUPPORTED_LANGUAGES},
    **{ext.lstrip("."): lang for ext, lang in EXT_TO_LANG.items()},
    **EXT_TO_LANG,
    "c++": "cpp",
    "c#": "csharp",
    "bash": "shell",
    "sh": "shell",
    "tex": "latex",
}

_SNAKE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
_CAMEL_RE = re.compile(r"^[a-z]+(?:[A-Z][a-z0-9]*)+$")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,48}\b")

_KEYWORDS = {
    "if", "else", "elif", "for", "while", "return", "def", "class", "import", "from", "as", "try",
    "except", "finally", "with", "lambda", "yield", "async", "await", "True", "False", "None",
    "int", "float", "double", "char", "void", "bool", "auto", "const", "static", "struct", "enum",
    "namespace", "using", "template", "typename", "public", "private", "protected", "virtual",
    "include", "std", "vector", "string", "size_t", "nullptr", "function", "var", "let", "new",
    "export", "default", "interface", "type", "extends", "implements", "package", "fn", "mut",
    "impl", "pub", "match", "use", "crate", "func", "chan", "defer", "go", "select", "where",
    "from", "join", "group", "order", "insert", "update", "delete", "create", "table", "begin",
    "end", "documentclass", "usepackage", "section", "echo", "fi", "done", "then",
}

_BOILERPLATE_PATTERNS = [
    re.compile(r"\b(?:example usage|time complexity|space complexity|edge case|helper function)\b", re.I),
    re.compile(r"@param\b|@returns?\b|@throws\b|\\param\b|<summary>", re.I),
    re.compile(r"#\s*(?:Step \d+|Initialize|Ensure|Check if|Calculate|Iterate|Return the)\b", re.I),
    re.compile(r"//\s*(?:Step \d+|Initialize|Ensure|Check if|Calculate|Iterate|Return the)\b", re.I),
]


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def detect_language(code: str, filename: str = "", hint: Optional[str] = None) -> Tuple[str, bool]:
    """Return `(canonical_lang, auto_detected)`."""
    if hint and hint.strip().lower() not in ("", "auto"):
        h = hint.strip().lower()
        if h in ALIAS_TO_LANG:
            return ALIAS_TO_LANG[h], False
    if filename:
        low = filename.strip().lower()
        for ext, lang in sorted(EXT_TO_LANG.items(), key=lambda kv: -len(kv[0])):
            if low.endswith(ext):
                return lang, False

    s = code.strip()
    if re.search(r"\\documentclass|\\begin\{[a-zA-Z*]+\}|\\usepackage", s):
        return "latex", True
    if re.search(r"^\s*<!DOCTYPE\s+html|<html[\s>]|<div[\s>]|</(?:div|span|body|head)>", s, re.I | re.M):
        return "html", True
    if re.search(r"^\s*<\?php\b|\$[a-zA-Z_]\w*\s*=", s, re.M) and "<?php" in s.lower():
        return "php", True
    if re.search(r"^\s*#!\s*/(?:usr/)?bin/(?:env\s+)?(?:ba)?sh\b|\b(?:fi|esac)\b", s, re.M):
        return "shell", True
    if re.search(r"\bSELECT\b.+\bFROM\b|\bCREATE\s+TABLE\b|\bINSERT\s+INTO\b", s, re.I | re.S):
        return "sql", True
    if re.search(r"\bfn\s+\w+\s*\(|let\s+mut\s+|\bimpl\b.+for\b|println!\s*\(", s):
        return "rust", True
    if re.search(r"^\s*package\s+\w+|\bfunc\s+(?:\([^)]+\)\s*)?\w+\s*\(|:=\s*", s, re.M):
        return "go", True
    if re.search(r"#include\s*<[^>]+>|\bstd::\w+|\btemplate\s*<", s):
        if re.search(r"\bstd::|\bclass\s+\w+|\btemplate\s*<|\bnamespace\s+\w+|iostream|vector>", s):
            return "cpp", True
        return "c", True
    if re.search(r"\busing\s+System\b|\bnamespace\s+[\w.]+\s*\{|\bConsole\.Write", s):
        return "csharp", True
    if re.search(r"\bpublic\s+(?:class|interface)\s+\w+|\bSystem\.out\.print", s):
        return "java", True
    if re.search(r":\s*(?:string|number|boolean|any|void|Record<|Promise<)\b|\binterface\s+\w+\s*\{", s):
        if re.search(r"<[A-Z]\w*[\s/>]|return\s*\(\s*<", s):
            return "tsx", True
        return "typescript", True
    if re.search(r"\b(?:const|let|function)\s+\w+|=>\s*\{|console\.log\(", s):
        if re.search(r"<[A-Z]\w*[\s/>]|return\s*\(\s*<", s):
            return "jsx", True
        return "javascript", True
    if re.search(r"^\s*def\s+\w+.*\n.*\bend\b", s, re.M | re.S) and ":" not in s.splitlines()[0]:
        return "ruby", True
    if re.search(r"^\s*[.#]?[a-zA-Z][\w-]*\s*\{[^}]*:[^{}]*;\s*\}", s, re.M | re.S) and "function" not in s:
        return "css", True
    try:
        ast.parse(code)
        return "python", True
    except Exception:
        pass
    if re.search(r"^\s*(?:def|class|import|from)\s+\w+", s, re.M):
        return "python", True
    return "python", True


# ----------------------------------------------------------------------------- stylometry (15%)
class _PyASTVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.defs = 0
        self.docstrings = 0
        self.funcs = 0
        self.typed_funcs = 0
        self.identifiers: List[str] = []

    def _check_doc(self, node) -> None:
        self.defs += 1
        if ast.get_docstring(node):
            self.docstrings += 1

    def visit_Module(self, node):
        if node.body:
            self._check_doc(node)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.identifiers.append(node.name)
        self._check_doc(node)
        self.generic_visit(node)

    def _visit_fn(self, node):
        self.identifiers.append(node.name)
        self._check_doc(node)
        self.funcs += 1
        args = node.args
        all_args = args.posonlyargs + args.args + args.kwonlyargs + [a for a in (args.vararg, args.kwarg) if a]
        real = [a for a in all_args if a.arg not in ("self", "cls")]
        for a in real:
            self.identifiers.append(a.arg)
        if node.returns is not None or (real and all(a.annotation is not None for a in real)):
            self.typed_funcs += 1
        self.generic_visit(node)

    visit_FunctionDef = _visit_fn
    visit_AsyncFunctionDef = _visit_fn

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.identifiers.append(node.id)


def compute_code_stylometry(code: str, lang: str) -> Tuple[float, dict, List[dict]]:
    """Compute universal + Python-AST supporting stylometry score [0..100], metrics, and bilingual bullets."""
    non_empty_lines = [ln for ln in code.splitlines() if ln.strip()]
    loc = max(1, len(non_empty_lines))

    # Comment & doc-comment counting across languages
    comment_lines = 0
    doc_blocks = 0
    if lang == "python":
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type == tokenize.COMMENT:
                    comment_lines += 1
        except Exception:
            comment_lines = sum(1 for ln in non_empty_lines if ln.lstrip().startswith("#"))
    elif lang in ("latex",):
        comment_lines = sum(1 for ln in non_empty_lines if ln.lstrip().startswith("%"))
    elif lang in ("sql",):
        comment_lines = sum(1 for ln in non_empty_lines if ln.lstrip().startswith("--"))
        doc_blocks = len(re.findall(r"/\*[\s\S]*?\*/", code))
    elif lang in ("html",):
        doc_blocks = len(re.findall(r"<!--[\s\S]*?-->", code))
        comment_lines = doc_blocks
    else:
        slash_comments = sum(1 for ln in non_empty_lines if ln.lstrip().startswith(("//", "#")))
        block_matches = re.findall(r"/\*[\s\S]*?\*/", code)
        doc_blocks = sum(1 for m in block_matches if m.startswith(("/**", "/*!", "///")))
        block_lines = sum(m.count("\n") + 1 for m in block_matches)
        comment_lines = slash_comments + block_lines

    comment_ratio = min(1.0, comment_lines / loc)

    # Identifiers
    py_doc_cov = None
    py_type_cov = None
    identifiers: List[str] = []
    if lang == "python":
        try:
            tree = ast.parse(code)
            vis = _PyASTVisitor()
            vis.visit(tree)
            identifiers = [x for x in vis.identifiers if x not in ("_", "__")]
            if vis.defs > 0:
                py_doc_cov = vis.docstrings / vis.defs
            if vis.funcs > 0:
                py_type_cov = vis.typed_funcs / vis.funcs
        except Exception:
            pass

    if not identifiers:
        raw_ids = _IDENT_RE.findall(code)
        identifiers = [w for w in raw_ids if w not in _KEYWORDS and not w.isupper()]

    avg_ident_len = sum(len(x) for x in identifiers) / len(identifiers) if identifiers else 0.0
    ident_entropy = (
        sum(shannon_entropy(x.strip("_").lower()) for x in identifiers) / len(identifiers)
        if identifiers
        else 0.0
    )
    single_char_ratio = (
        sum(1 for x in identifiers if len(x.strip("_")) <= 1) / len(identifiers) if identifiers else 0.0
    )

    snake_cnt = sum(1 for x in identifiers if _SNAKE_RE.match(x.strip("_")))
    camel_cnt = sum(1 for x in identifiers if _CAMEL_RE.match(x.strip("_")))
    style_mixed = (
        snake_cnt >= 2
        and camel_cnt >= 2
        and (min(snake_cnt, camel_cnt) / max(snake_cnt, camel_cnt)) >= 0.2
    )

    boilerplate_hits = sum(len(p.findall(code)) for p in _BOILERPLATE_PATTERNS)

    # Neutral baseline is 50.0 so clean, uncommented AI code isn't artificially penalized down!
    score = 50.0
    if avg_ident_len >= 8.5:
        score += 12.0
    elif avg_ident_len <= 4.8 and identifiers:
        score -= 12.0

    if single_char_ratio >= 0.30:
        score -= 10.0
    elif identifiers and single_char_ratio <= 0.05:
        score += 6.0

    if style_mixed:
        score -= 14.0
    elif (snake_cnt + camel_cnt) >= 4:
        score += 6.0

    if comment_ratio >= 0.16:
        score += 10.0
    if doc_blocks >= 1 or (py_doc_cov is not None and py_doc_cov >= 0.65):
        score += 10.0
    if py_type_cov is not None and py_type_cov >= 0.7:
        score += 6.0
    if boilerplate_hits >= 1:
        score += min(12.0, 5.0 * boilerplate_hits)

    score = max(5.0, min(95.0, score))

    bullets: List[dict] = []
    if style_mixed:
        bullets.append(L(
            f"İsimlendirme stili karışık ({snake_cnt} snake_case / {camel_cnt} camelCase); insan düzenlemesi sinyali.",
            f"Mixed naming conventions ({snake_cnt} snake_case / {camel_cnt} camelCase); human-editing signal.",
        ))
    elif (snake_cnt + camel_cnt) >= 3:
        dom = "snake_case" if snake_cnt >= camel_cnt else "camelCase"
        bullets.append(L(
            f"Tutarlı isimlendirme stili ({dom}, ort. uzunluk {avg_ident_len:.1f} karakter, entropi {ident_entropy:.2f} bit).",
            f"Consistent naming convention ({dom}, avg length {avg_ident_len:.1f} chars, entropy {ident_entropy:.2f} bits).",
        ))

    if boilerplate_hits > 0 or doc_blocks > 0 or (py_doc_cov is not None and py_doc_cov >= 0.5):
        bullets.append(L(
            f"Yapılandırılmış dokümantasyon/şablon izleri bulundu (yorum oranı %{comment_ratio * 100:.1f}).",
            f"Structured documentation/boilerplate markers detected (comment density {comment_ratio * 100:.1f}%).",
        ))
    else:
        bullets.append(L(
            f"Yorum yoğunluğu %{comment_ratio * 100:.1f} ({loc} kod satırı).",
            f"Comment density {comment_ratio * 100:.1f}% across {loc} non-empty lines.",
        ))

    metrics = {
        "lines_of_code": loc,
        "comment_ratio": round(comment_ratio, 4),
        "doc_blocks": doc_blocks,
        "docstring_coverage": round(py_doc_cov, 4) if py_doc_cov is not None else None,
        "type_hint_coverage": round(py_type_cov, 4) if py_type_cov is not None else None,
        "avg_identifier_length": round(avg_ident_len, 2),
        "naming_entropy_per_name": round(ident_entropy, 3),
        "single_letter_ratio": round(single_char_ratio, 3),
        "style_counts": {"snake_case": snake_cnt, "camelCase": camel_cnt},
        "style_mixed": style_mixed,
        "boilerplate_hits": boilerplate_hits,
    }
    return round(score, 1), metrics, bullets


# ----------------------------------------------------------------------------- line heatmap
def build_line_scores(
    code: str,
    offsets: List[Tuple[int, int]],
    tok_ai: np.ndarray,
    tok_seen: np.ndarray,
    global_prob: float,
) -> List[dict]:
    """Map per-token surprisal/curvature probabilities onto source code lines."""
    lines = code.split("\n")
    n_lines = len(lines)
    raw_scores: List[Optional[float]] = [None] * n_lines

    # Pre-index non-whitespace tokens by character midpoint
    tok_entries = []
    for idx, (c0, c1) in enumerate(offsets):
        if idx == 0 or not tok_seen[idx] or c1 <= c0:
            continue
        seg = code[c0:c1]
        if not seg.strip():
            continue
        tok_entries.append(((c0 + c1) * 0.5, float(tok_ai[idx])))

    pos = 0
    t_ptr = 0
    n_tok = len(tok_entries)
    for li, ln in enumerate(lines):
        start = pos
        end = pos + len(ln)
        pos = end + 1  # +1 for '\n'
        stripped = ln.strip()
        if not stripped or stripped in ("{", "}", "};", ");", ")", "]"):
            continue
        vals = []
        while t_ptr < n_tok and tok_entries[t_ptr][0] < start:
            t_ptr += 1
        k = t_ptr
        while k < n_tok and tok_entries[k][0] <= end:
            vals.append(tok_entries[k][1])
            k += 1
        if vals:
            raw_scores[li] = float(np.mean(vals))

    # Light 3-line smoothing across non-empty code lines so syntactic micro-tokens don't flicker,
    # nudged slightly toward the calibrated sequence probability for visual coherence.
    prior = max(0.0, min(1.0, global_prob / 100.0))
    out: List[dict] = []
    for li, ln in enumerate(lines):
        if raw_scores[li] is None:
            val = prior * 0.5 if not ln.strip() else prior
        else:
            neigh = [raw_scores[j] for j in (li - 1, li, li + 1) if 0 <= j < n_lines and raw_scores[j] is not None]
            local = 0.6 * raw_scores[li] + 0.4 * float(np.mean(neigh))
            val = 0.72 * local + 0.28 * prior
        out.append({
            "line": li + 1,
            "text": ln[:400],
            "ai_likelihood": round(max(0.0, min(1.0, val)), 3),
        })
    return out


# ----------------------------------------------------------------------------- main entry
def analyze_code(
    code: str,
    mode: str = config.DEFAULT_MODE,
    language: Optional[str] = None,
    filename: str = "",
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    clean = code.replace("\r\n", "\n")
    if not clean.strip():
        raise ValueError("empty_input")

    lang, auto_detected = detect_language(clean, filename=filename, hint=language)
    lang_label = SUPPORTED_LANGUAGES.get(lang, {"name": lang.upper()})["name"]

    pair = config.CODE_LM[mode]
    approx_m = 1540 if "1.5B" in pair.observer else 500
    fallback_used = False

    try:
        lm = run_dual_lm_forensics(
            clean,
            pair=pair,
            approx_params_m=approx_m,
            progress=progress,
            cancelled=cancelled,
            release_after=True,
        )
    except ModelLoadError:
        if mode == "max":
            fallback_used = True
            pair = config.CODE_LM["fast"]
            lm = run_dual_lm_forensics(
                clean,
                pair=pair,
                approx_params_m=500,
                progress=progress,
                cancelled=cancelled,
                release_after=True,
            )
        else:
            raise

    n_tokens = lm["n_tokens"]
    stylo_score, metrics, stylo_bullets = compute_code_stylometry(clean, lang)

    warnings: List[dict] = []
    if auto_detected:
        warnings.append(warning_payload("language_guess"))
    if fallback_used:
        warnings.append(warning_payload("fallback_model"))

    # Data Sufficiency Guardrail (< 30 tokens)
    if n_tokens < config.MIN_CODE_TOKENS or lm.get("insufficient_tokens"):
        warnings.insert(0, warning_payload("low_confidence_code"))
        return {
            "language": lang,
            "language_name": lang_label,
            "language_auto_detected": auto_detected,
            "supported_languages": [
                {"key": k, "name": v["name"], "extensions": v["ext"]}
                for k, v in SUPPORTED_LANGUAGES.items()
            ],
            "mode": mode,
            "mode_label": MODE_NAMES[mode],
            "badge": BADGES[mode],
            "low_confidence": True,
            "ai_probability": None,
            "ai_signal_score": None,
            "neural_score": None,
            "heuristic_score": stylo_score,
            "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
            "verdict": calibration.standardized_verdict(None, low_confidence=True),
            "signals": {},
            "metrics": {**metrics, "token_count": n_tokens},
            "line_scores": [
                {"line": i + 1, "text": ln[:400], "ai_likelihood": 0.5}
                for i, ln in enumerate(clean.split("\n"))
            ],
            "reasons": [
                L(
                    f"Girdi yalnızca {n_tokens} token içeriyor (minimum {config.MIN_CODE_TOKENS} token gerekli).",
                    f"Input contains only {n_tokens} tokens (minimum {config.MIN_CODE_TOKENS} tokens required).",
                )
            ],
            "warnings": warnings,
        }

    neural_pct = lm["calibration"]["neural_score"]
    fused_pct = calibration.fuse_scores(neural_pct, stylo_score)
    verdict = calibration.standardized_verdict(fused_pct, low_confidence=False)
    sig = lm["signals"]

    reasons: List[dict] = [
        L(
            f"Code-Binoculars oranı: {sig['binoculars_ratio']:.4f} "
            f"(Gözlemci log-PPL {sig['observer_log_ppl']:.3f} / Çapraz-PPL {sig['cross_log_ppl']:.3f}) → "
            f"%{lm['calibration']['components']['binoculars_ai_pct']} AI sinyali.",
            f"Code-Binoculars ratio: {sig['binoculars_ratio']:.4f} "
            f"(Observer log-PPL {sig['observer_log_ppl']:.3f} / Cross-PPL {sig['cross_log_ppl']:.3f}) → "
            f"{lm['calibration']['components']['binoculars_ai_pct']}% AI signal.",
        ),
        L(
            f"Fast-DetectGPT koşullu olasılık eğriliği (d): {sig['fast_detectgpt_curvature_d']:+.2f} → "
            f"%{lm['calibration']['components']['curvature_ai_pct']} AI sinyali.",
            f"Fast-DetectGPT conditional probability curvature (d): {sig['fast_detectgpt_curvature_d']:+.2f} → "
            f"{lm['calibration']['components']['curvature_ai_pct']}% AI signal.",
        ),
        L(
            f"İlk-5 token isabet oranı: %{sig['top5_token_hit_rate'] * 100:.1f} • "
            f"Ortalama log-sıra: {sig['mean_log_rank']:.3f}.",
            f"Top-5 token hit rate: {sig['top5_token_hit_rate'] * 100:.1f}% • "
            f"Mean log-rank: {sig['mean_log_rank']:.3f}.",
        ),
        L(
            f"Kalibre füzyon: %85 Nöral (%{neural_pct}) + %15 Stilometri (%{stylo_score}) = %{fused_pct}.",
            f"Calibrated fusion: 85% Neural ({neural_pct}%) + 15% Stylometry ({stylo_score}%) = {fused_pct}%.",
        ),
        *stylo_bullets,
    ]

    line_scores = build_line_scores(
        clean,
        lm["offsets"],
        lm["token_ai_likelihood"],
        lm["token_seen"],
        fused_pct,
    )
    warnings.append(warning_payload("heuristic_only"))

    return {
        "language": lang,
        "language_name": lang_label,
        "language_auto_detected": auto_detected,
        "supported_languages": [
            {"key": k, "name": v["name"], "extensions": v["ext"]}
            for k, v in SUPPORTED_LANGUAGES.items()
        ],
        "mode": mode,
        "mode_label": MODE_NAMES[mode],
        "badge": BADGES[mode],
        "low_confidence": False,
        "ai_probability": fused_pct,
        "ai_signal_score": fused_pct,  # backwards-compatible alias
        "neural_score": neural_pct,
        "heuristic_score": stylo_score,
        "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
        "verdict": verdict,
        "models": lm["models"],
        "signals": {
            **sig,
            "sub_probabilities": lm["calibration"]["components"],
        },
        "metrics": {**metrics, "token_count": n_tokens, "elapsed_seconds": lm["elapsed_seconds"]},
        "line_scores": line_scores,
        "reasons": reasons,
        "warnings": warnings,
    }
