"""Markdown Preprocessor & Fragmented / Table / Noisy-OCR Input Guardrail (`backend/core/text_cleaner.py`).

1. `preprocess_text_input(raw_text)`:
   - Detects fragmented tables, file-extension lists, directory trees, and garbled multi-column
     OCR outputs (including stray CJK artifacts like `三` mixed into Latin/Turkish text).
   - Strips Markdown formatting noise (`|`, `---`, `` ` ``, `**`, `###`, badges/URLs, `<br>`,
     fenced code blocks, ASCII trees, and emojis) while preserving clean natural-language
     sentences so neural models score actual prose rather than Markdown syntax.
"""
from __future__ import annotations

import re
from typing import Tuple

from core.i18n import L

FRAGMENTED_INPUT_WARNING = L(
    "Tablo, dosya listesi veya bozuk OCR metni tespit edildi. Güvenilir AI tespiti için en az 2–3 cümlelik düz paragraf seçin.",
    "Table, file list, or noisy OCR text detected. For reliable AI detection, select clean prose paragraphs (at least 2–3 full sentences).",
)

_LATIN_TR_LETTER_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EMOJI_RE = re.compile(
    r"[\U0001F1E0-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B50\uFE0F\u200D]+"
)
_FILE_EXT_RE = re.compile(
    r"(?:^|[\s(`\"'/\\,])(?:\.[a-z0-9]{1,5}\b|[\w.-]+\.(?:py|js|ts|jsx|tsx|cpp|hpp|c|h|java|cs|go|rs|php|rb|"
    r"html|css|json|yaml|yml|toml|xml|sql|sh|bat|ps1|mp4|mov|webm|mkv|avi|wav|mp3|ogg|m4a|flac|"
    r"pdf|pptx|docx|tex|md|txt|png|jpg|jpeg|onnx|safetensors|pt|pth|bin))\b",
    re.I,
)
_TREE_LINE_RE = re.compile(r"^\s*(?:[├└│─|+`]{1,4}\s*|[-\w./\\]+\s+#\s+)")
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_FULL_SENTENCE_RE = re.compile(
    r"[A-ZÇĞİÖŞÜ][^\n.!?]{25,450}[.!?](?:\s|$)"
)
_WORD_RE = re.compile(r"\b[A-Za-zÇĞİÖŞÜçğıöşü]{2,}\b")


def _clean_inline_code(match: re.Match) -> str:
    inner = match.group(1).strip()
    if not inner:
        return ""
    # Drop pure file extensions, paths, CLI commands, HTTP routes, or punctuation symbols
    if (
        inner.startswith((".", "/", "--", "http"))
        or "/" in inner
        or "\\" in inner
        or inner in ("|", "---", "**", "###", "<br>")
        or re.match(r"^(?:GET|POST|PUT|DELETE)\s+/", inner)
        or re.match(r"^[\w.-]+\.[a-z0-9]{1,6}$", inner, re.I)
    ):
        return ""
    # Keep readable technical words without backticks (e.g. `float32` -> float32)
    return inner.replace("_", " ")


def strip_markdown_to_prose(raw: str) -> Tuple[str, dict]:
    """Strip Markdown tables, code fences, badges, URLs, backticks, headings, and emojis into clean prose."""
    t = raw.replace("\r\n", "\n")

    # 1) Remove fenced code blocks
    t, n_code_blocks = _FENCED_CODE_RE.subn("\n", t)

    # 2) Process line-by-line for Markdown tables, horizontal rules, and ASCII directory trees
    kept_lines = []
    table_rows = 0
    tree_lines = 0
    for ln in t.split("\n"):
        s = ln.strip()
        if not s:
            kept_lines.append("")
            continue
        if _MD_TABLE_SEP_RE.match(s) or re.match(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", s):
            table_rows += 1
            continue
        if any(ch in s for ch in ("├──", "└──", "│")):
            tree_lines += 1
            continue
        # Markdown pipe table row
        if s.count("|") >= 2:
            table_rows += 1
            cells = [c.strip() for c in s.strip("|").split("|")]
            # Rescue only genuine multi-word prose sentences inside descriptive table cells
            for cell in cells:
                clean_cell = re.sub(r"<br\s*/?>", " ", cell, flags=re.I)
                clean_cell = re.sub(r"`[^`]*`", " ", clean_cell)
                clean_cell = re.sub(r"[*_~]+", "", clean_cell).strip()
                if len(_WORD_RE.findall(clean_cell)) >= 11 and re.search(r"[.!?]$", clean_cell):
                    kept_lines.append(clean_cell)
            continue
        kept_lines.append(ln)

    t = "\n".join(kept_lines)

    # 3) Strip Markdown badges/images `![alt](url)`, unwrap links `[text](url)` -> `text`, strip bare URLs
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]+)\]\((?:https?://|file:///|mailto:|#)[^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", " ", t)

    # 4) Strip HTML tags (`<br>`, `<mark>`, etc.), bilingual `[TR]`/`[EN]` tags, and inline code backticks
    t = re.sub(r"<[^>]{1,60}>", " ", t)
    t = re.sub(r"^\s*\*\*?\[(?:TR|EN)\]\*\*?\s*", "", t, flags=re.M)
    t = re.sub(r"\[(?:TR|EN)\]\s*", "", t)
    t = re.sub(r"`([^`\n]{1,120})`", _clean_inline_code, t)

    # 5) Strip Markdown section heading lines (`### Title`) so dangling non-sentence headers don't distort LM perplexity
    md_markers = len(re.findall(r"(?:^\s*#{1,6}\s+|\*\*|__)", t, flags=re.M))
    t = re.sub(r"^\s*#{1,6}\s+[^\n]*$", "", t, flags=re.M)
    t = re.sub(r"^\s*>\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*[-*+•]\s+", "", t, flags=re.M)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"__([^_]+)__", r"\1", t)
    t = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", t)

    # 6) Strip emojis / pictographs
    t, n_emojis = _EMOJI_RE.subn(" ", t)

    # 7) Remove isolated 1-2 char CJK OCR noise tokens when the text is predominantly Latin/Turkish
    latin_cnt = len(_LATIN_TR_LETTER_RE.findall(t))
    cjk_cnt = len(_CJK_RE.findall(t))
    if latin_cnt >= 20 and latin_cnt / max(1, latin_cnt + cjk_cnt) >= 0.85 and cjk_cnt > 0:
        t = re.sub(r"(?:^|\s)[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]{1,2}(?=\s|$|[.,;:!?])", " ", t)

    # Normalize punctuation spacing & blank lines
    t = re.sub(r"\(\s*\)", " ", t)
    t = re.sub(r"[ \t]+([,.;:!?])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    is_markdown = bool(n_code_blocks or table_rows or tree_lines or md_markers >= 2 or n_emojis >= 2)
    return t, {
        "markdown_cleaned": is_markdown,
        "stripped_code_blocks": n_code_blocks,
        "stripped_table_rows": table_rows,
        "stripped_tree_lines": tree_lines,
        "stripped_emojis": n_emojis,
    }


def preprocess_text_input(raw: str) -> Tuple[str, dict]:
    """Clean Markdown/OCR noise and evaluate whether the input is valid prose vs. fragmented table/OCR noise."""
    raw_norm = raw.replace("\r\n", "\n").strip()
    raw_lines = [ln.strip() for ln in raw_norm.split("\n") if ln.strip()]
    n_raw_lines = len(raw_lines)

    raw_words = _WORD_RE.findall(raw_norm)
    n_raw_words = len(raw_words)
    ext_hits = len(_FILE_EXT_RE.findall(raw_norm))

    latin_cnt = len(_LATIN_TR_LETTER_RE.findall(raw_norm))
    cjk_cnt = len(_CJK_RE.findall(raw_norm))
    replacement_cnt = raw_norm.count("\ufffd")
    dominant_latin = (latin_cnt / max(1, latin_cnt + cjk_cnt)) >= 0.75 if (latin_cnt + cjk_cnt) > 0 else True

    # Count fragmented non-sentence lines in raw input (short cell-like lines or multi-column pipe/tab dumps)
    short_non_sent_lines = sum(
        1
        for ln in raw_lines
        if len(_WORD_RE.findall(ln)) <= 5 and not re.search(r"[.!?…][\"')]*$", ln)
    )
    pipe_or_tab_lines = sum(1 for ln in raw_lines if ln.count("|") >= 2 or "\t" in ln)

    cleaned, md_meta = strip_markdown_to_prose(raw_norm)
    clean_words = _WORD_RE.findall(cleaned)
    n_clean_words = len(clean_words)
    clean_ext_hits = len(_FILE_EXT_RE.findall(cleaned))
    full_sentences = _FULL_SENTENCE_RE.findall(cleaned)
    n_sentences = len(full_sentences)

    # Also count relaxed sentences (>= 6 words ending with sentence punctuation)
    relaxed_sents = [
        s.strip()
        for s in re.split(r"(?<=[.!?…])\s+|\n+", cleaned)
        if len(_WORD_RE.findall(s)) >= 6 and re.search(r"[.!?…][\"')]*$", s.strip())
    ]
    n_valid_sents = max(n_sentences, len(relaxed_sents))

    noisy_reasons = []
    # Rule 1: High density of file extensions / paths remaining in cleaned text (or raw dump without >=3 clean prose sentences)
    if (clean_ext_hits >= 4 and clean_ext_hits / max(1, n_clean_words) >= 0.06) or (
        ext_hits >= 5 and (n_valid_sents < 3 or ext_hits / max(1, n_raw_words) >= 0.12)
    ):
        noisy_reasons.append("high_file_extension_density")

    # Rule 2: Stray CJK / garbled OCR symbols mixed into Latin/Turkish text without solid paragraph structure
    if dominant_latin and (cjk_cnt >= 1 or replacement_cnt >= 2):
        if n_valid_sents < 3 or (cjk_cnt + replacement_cnt) / max(1, n_raw_words) >= 0.015:
            noisy_reasons.append("mixed_script_ocr_artifacts")

    # Rule 3: Multi-line table / UI menu / fragmented OCR dump lacking >= 2 real prose sentences
    if n_raw_lines >= 4 and (short_non_sent_lines / max(1, n_raw_lines) >= 0.65) and n_valid_sents < 3:
        noisy_reasons.append("fragmented_non_sentence_lines")

    if pipe_or_tab_lines >= 3 and n_valid_sents < 2:
        noisy_reasons.append("pure_table_without_prose")

    # Rule 4: Markdown stripping removed almost everything because input was pure code/table/file-list
    if n_raw_words >= 25 and n_clean_words < 35 and n_valid_sents < 2:
        noisy_reasons.append("non_prose_markup_only")

    is_fragmented = len(noisy_reasons) > 0
    quality = {
        **md_meta,
        "is_fragmented_or_noisy": is_fragmented,
        "reasons": noisy_reasons,
        "file_extension_hits": ext_hits,
        "cjk_artifact_chars": cjk_cnt,
        "valid_sentence_count": n_valid_sents,
        "clean_word_count": n_clean_words,
        "input_warning": FRAGMENTED_INPUT_WARNING if is_fragmented else None,
    }
    return (cleaned if cleaned else raw_norm), quality
