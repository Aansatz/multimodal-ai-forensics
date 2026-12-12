"""LaTeX / Overleaf source detector and prose extractor (`backend/core/latex_cleaner.py`).

Strips LaTeX preamble, `%` comments, math environments (`$...$`, `$$...$$`, `\\[...\\]`,
`\\begin{equation}...\\end{equation}`, `align`, etc.), tables/TikZ/listings, and formatting
commands while preserving clean natural-language prose (title, abstract, section headings,
body paragraphs, figure/table captions, and bibliography entries) for fast & accurate
Binoculars + Fast-DetectGPT + Explainable Forensic Evidence analysis.
"""
from __future__ import annotations

import re
from typing import Tuple

_STRONG_LATEX_RE = re.compile(
    r"\\(?:documentclass|begin\s*\{\s*(?:document|abstract|equation\*?|align\*?|itemize|enumerate|figure\*?|table\*?)\s*\}|"
    r"(?:sub)*section\*?\s*\{|usepackage(?:\[[^\]]*\])?\s*\{)",
    re.I,
)
_AUX_LATEX_CMD_RE = re.compile(
    r"\\(?:cite[tp*]?(?:\[[^\]]*\])?\{|ref\{|eqref\{|label\{|textbf\{|textit\{|emph\{|caption\{|maketitle\b|item\b)"
)

# Environments whose entire body is non-prose math, layout, tables, or code
_STRIP_ENV_NAMES = (
    r"equation\*?|align\*?|alignat\*?|flalign\*?|gather\*?|multline\*?|eqnarray\*?|displaymath|math|"
    r"tikzpicture|pgfpicture|lstlisting|minted|verbatim|tabular\*?|tabularx|longtable|array|"
    r"matrix|pmatrix|bmatrix|vmatrix|Vmatrix|cases|split|subequations|algorithmic|algorithm\*?"
)
_STRIP_ENV_RE = re.compile(
    rf"\\begin\s*\{{\s*(?P<env>{_STRIP_ENV_NAMES})\s*\}}[\s\S]*?\\end\s*\{{\s*(?P=env)\s*\}}",
    re.I,
)

# Comment stripping (unescaped `%` to end of line)
_COMMENT_RE = re.compile(r"(?<!\\)%[^\n]*")

# Heading commands whose brace argument should become a clean standalone section heading
_HEADING_CMD_RE = re.compile(
    r"\\(?:part|chapter|(?:sub){0,2}section|paragraph)\*?(?:\[[^\]]*\])?\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
)

# Text-wrapping macros whose inner text should be kept (run iteratively to unwrap nesting)
_UNWRAP_CMD_RE = re.compile(
    r"\\(?:textbf|textit|emph|underline|textrm|textsf|texttt|textsc|textnormal|text|mbox|footnote|caption)"
    r"(?:\[[^\]]*\])?\s*\{([^{}]*)\}"
)

# Reference / layout commands with brace arguments that should be completely removed
_DROP_ARG_CMD_RE = re.compile(
    r"\\(?:cite[a-zA-Z*]*|nocite|ref|eqref|pageref|autoref|cref|Cref|label|bibliography|bibliographystyle|"
    r"includegraphics|input|include|hspace\*?|vspace\*?|setlength|addtolength|setcounter|pagenumbering|"
    r"thispagestyle|pagestyle|color|textcolor|url|href)(?:\[[^\]]*\])?\s*\{[^{}]*\}"
)
# `\href{url}{visible text}` -> keep visible text before dropping remaining commands
_HREF_RE = re.compile(r"\\href\s*\{[^{}]*\}\s*\{([^{}]*)\}")

# Standalone zero-argument formatting/layout commands
_BARE_CMD_RE = re.compile(
    r"\\(?:maketitle|tableofcontents|listoffigures|listoftables|noindent|centering|raggedright|raggedleft|"
    r"clearpage|cleardoublepage|newpage|pagebreak|linebreak|bigskip|medskip|smallskip|par|quad|qquad|"
    r"footnotesize|scriptsize|tiny|small|normalsize|large|Large|LARGE|huge|Huge|bf|it|rm|sf|tt|em|"
    r"makeatletter|makeatother|allowdisplaybreaks|appendix)\b\*?"
)


def is_latex_source(text: str, filename: str = "") -> bool:
    """Return True if the uploaded file is `.tex` or pasted text is Overleaf / LaTeX source."""
    if filename and filename.strip().lower().endswith((".tex", ".latex", ".ltx")):
        return True
    sample = text[:25000]
    if _STRONG_LATEX_RE.search(sample):
        return True
    if len(_AUX_LATEX_CMD_RE.findall(sample)) >= 3:
        return True
    return False


def _extract_braced(src: str, cmd: str) -> str:
    """Extract simple `{...}` argument of e.g. `\\title{...}` supporting one level of nested braces."""
    m = re.search(rf"\\{cmd}(?:\[[^\]]*\])?\s*\{{([^{{}}]*(?:\{{[^{{}}]*\}}[^{{}}]*)*)\}}", src)
    return m.group(1).strip() if m else ""


def clean_latex_to_prose(src: str) -> Tuple[str, dict]:
    """Convert raw Overleaf / LaTeX source into clean structured prose while tracking cleanup telemetry."""
    orig_len = len(src)
    t = src.replace("\r\n", "\n")

    # 1) Strip `%` comments (keep escaped `\%`)
    comment_count = len(_COMMENT_RE.findall(t))
    t = _COMMENT_RE.sub("", t)

    # 2) Rescue `\title{...}` from preamble before stripping `\documentclass ... \begin{document}`
    preamble_title = ""
    begin_doc = re.search(r"\\begin\s*\{\s*document\s*\}", t, re.I)
    if begin_doc:
        preamble = t[: begin_doc.start()]
        preamble_title = _extract_braced(preamble, "title")
        t = t[begin_doc.end() :]

    end_doc = re.search(r"\\end\s*\{\s*document\s*\}", t, re.I)
    if end_doc:
        t = t[: end_doc.start()]

    # Also capture in-body `\title{...}` if present and remove `\author{...}`, `\affiliation{...}`, `\date{...}`
    body_title = _extract_braced(t, "title")
    title_text = body_title or preamble_title
    t = re.sub(
        r"\\(?:title|author|affil|affiliation|address|email|date|thanks|keywords)(?:\[[^\]]*\])?\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        "",
        t,
    )

    # 3) Convert `\begin{abstract}...\end{abstract}` into an explicit `Abstract` section
    t = re.sub(
        r"\\begin\s*\{\s*abstract\s*\}([\s\S]*?)\\end\s*\{\s*abstract\s*\}",
        r"\n\nAbstract\n\n\1\n\n",
        t,
        flags=re.I,
    )

    # 4) Format `\begin{thebibliography}...\end{thebibliography}` into `References` so forensic
    #    citation consistency checks (`arXiv:` vs `arxiv:`, ID typos) remain functional!
    def _fmt_bib(m: re.Match) -> str:
        body = m.group(1)
        body = re.sub(r"\\bibitem(?:\[[^\]]*\])?\s*\{[^{}]*\}", "\n• ", body)
        return f"\n\nReferences\n\n{body}\n\n"

    t = re.sub(
        r"\\begin\s*\{\s*thebibliography\s*\}(?:\{[^{}]*\})?([\s\S]*?)\\end\s*\{\s*thebibliography\s*\}",
        _fmt_bib,
        t,
        flags=re.I,
    )

    # 5) Strip math, TikZ, code-listing, and tabular environments (repeat twice in case of outer wrappers)
    math_blocks = 0
    for _ in range(2):
        matches = list(_STRIP_ENV_RE.finditer(t))
        math_blocks += len(matches)
        if not matches:
            break
        t = _STRIP_ENV_RE.sub(" ", t)

    # Unwrap container environments whose prose/captions we WANT to keep (`figure`, `table`, `itemize`, `enumerate`, `quote`)
    t = re.sub(
        r"\\(?:begin|end)\s*\{\s*(?:figure\*?|table\*?|itemize|enumerate|description|quote|quotation|center|flushleft|minipages?|theorem|lemma|proposition|corollary|remark|definition|proof)\s*\}(?:\[[^\]]*\])?",
        "\n",
        t,
        flags=re.I,
    )

    # 6) Strip display math `$$...$$`, `\[...\]`, and inline math `\(...\)`, `$...$`
    disp1, n1 = re.subn(r"\$\$[\s\S]*?\$\$", " ", t)
    disp2, n2 = re.subn(r"\\\[[\s\S]*?\\\]", " ", disp1)
    inl1, n3 = re.subn(r"\\\([\s\S]*?\\\)", " ", disp2)
    # Inline `$...$` (unescaped `$`, non-empty, up to 350 chars without blank-line paragraph jump)
    inl2, n4 = re.subn(r"(?<!\\)\$(?!\$)(?:[^$\n]|\\\n|\n(?!\n)){1,350}?(?<!\\)\$", " ", inl1)
    math_blocks += n1 + n2 + n3 + n4
    t = inl2

    # 7) Convert section headings into clean standalone lines
    section_matches = _HEADING_CMD_RE.findall(t)
    t = _HEADING_CMD_RE.sub(r"\n\n\1\n\n", t)

    # 8) Keep `\href{url}{text}` visible text, unwrap `\textbf{...}` / `\emph{...}` / `\caption{...}` iteratively
    t = _HREF_RE.sub(r"\1", t)
    for _ in range(4):
        new_t = _UNWRAP_CMD_RE.sub(r"\1", t)
        if new_t == t:
            break
        t = new_t

    # 9) Convert `\item` to bullet lines, drop `\cite{...}`, `\ref{...}`, `\label{...}`, `\includegraphics{...}`, etc.
    t = re.sub(r"\\item(?:\[[^\]]*\])?\s*", "\n• ", t)
    t = _DROP_ARG_CMD_RE.sub(" ", t)
    t = _BARE_CMD_RE.sub(" ", t)

    # Unescape common LaTeX punctuation & quotes, remove any leftover `\command` tokens and stray `{}` braces
    t = (
        t.replace("``", '"')
        .replace("''", '"')
        .replace("---", "—")
        .replace("--", "–")
        .replace("~", " ")
        .replace(r"\%", "%")
        .replace(r"\&", "&")
        .replace(r"\_", "_")
        .replace(r"\#", "#")
        .replace(r"\$", "$")
        .replace("\\\\", "\n")
    )
    # Generic remaining `\cmd{inner}` -> keep inner text if words, then strip bare `\cmd`
    for _ in range(2):
        t = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?\s*\{([^{}]*)\}", r" \1 ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?", " ", t)
    t = t.replace("{", "").replace("}", "")

    # Prepend rescued title if present
    if title_text:
        clean_title = _UNWRAP_CMD_RE.sub(r"\1", title_text)
        clean_title = re.sub(r"\\[a-zA-Z@]+\*?", " ", clean_title).replace("{", "").replace("}", "").strip()
        if clean_title:
            t = f"{clean_title}\n\n{t}"

    # Normalize spacing around punctuation (`"word ,"` -> `"word,"`, `"word ."` -> `"word."`) and blank lines
    t = re.sub(r"[ \t]+([,.;:!?])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    meta = {
        "is_latex": True,
        "stripped_comments": comment_count,
        "stripped_math_segments": math_blocks,
        "extracted_headings": len(section_matches),
        "original_chars": orig_len,
        "cleaned_chars": len(t),
    }
    return t, meta
