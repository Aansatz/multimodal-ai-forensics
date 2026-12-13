"""Explainable Forensic Evidence Extractor (`backend/core/forensic_evidence.py`).

Fast, CPU-friendly (zero extra heavy models) linguistic & document forensics scanner that
pinpoints exact quotes and page/slide/section numbers for:
  A) AI-Polish & LLM Cliché signatures (English & Turkish)
  B) Organic Human-Authorship & Revision Counter-Evidence (with OCR-garble filtering):
       1. Accidental duplicate words, stem/suffix stutter typos ("quantum antum"),
          short-window content echoes ("observations coming from observations"),
          and missing-space fused tokens ("rotatingAdS")
       2. Near-duplicate adjacent sentences (token Jaccard > 0.75 — copy-paste revision artifact)
       3. Reference / citation formatting inconsistencies (mixed `arXiv:` vs `arxiv:`,
          comma inside arXiv IDs, spacing/bracket quirks)
  C) Structural Section Style-Shift Diagnosis (e.g., Human-written core body + AI language
     polishing in Abstract / Conclusion / Acknowledgements).
"""
from __future__ import annotations

import bisect
import re
from typing import Dict, List, Optional, Sequence, Tuple

from core.i18n import L

# --------------------------------------------------------------------------- A. AI-Polish & LLM Clichés
AI_CLICHE_PATTERNS_EN: List[Tuple[str, re.Pattern]] = [
    ("intricate interplay", re.compile(r"\bintricate\s+interplay\b", re.I)),
    ("intricate relationship", re.compile(r"\bintricate\s+relationships?\b", re.I)),
    ("rich variety", re.compile(r"\brich\s+variety\s+of\b", re.I)),
    ("encapsulated in", re.compile(r"\bencapsulated\s+in\b", re.I)),
    ("delve into", re.compile(r"\bdelv(?:e|es|ed|ing)\s+into\b", re.I)),
    ("testament to", re.compile(r"\btestament\s+to\s+the\b", re.I)),
    ("underscore the", re.compile(r"\bunderscor(?:e|es|ed|ing)\s+the\b", re.I)),
    ("invaluable guidance", re.compile(r"\binvaluable\s+(?:guidance|insights?|support|feedback)\b", re.I)),
    ("significantly enhanced", re.compile(r"\bsignificantly\s+enhanc(?:ed|es|ing)\b", re.I)),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.I)),
    ("pivotal role", re.compile(r"\bpivotal\s+role\b", re.I)),
    ("comprehensive framework", re.compile(r"\bcomprehensive\s+framework\b", re.I)),
    ("in the realm of", re.compile(r"\bin\s+the\s+realms?\s+of\b", re.I)),
    ("sheds light on", re.compile(r"\bsheds?\s+(?:new\s+)?light\s+on\b", re.I)),
    ("paves the way", re.compile(r"\bpav(?:e|es|ing)\s+the\s+way\s+for\b", re.I)),
    ("tapestry of", re.compile(r"\btapestry\s+of\b", re.I)),
    ("seamless integration", re.compile(r"\bseamless(?:ly)?\s+integrat(?:ion|ed|ing)\b", re.I)),
    ("a plethora of", re.compile(r"\ba\s+plethora\s+of\b", re.I)),
    ("unwavering support", re.compile(r"\bunwavering\s+(?:support|commitment|encouragement)\b", re.I)),
    ("cornerstone of", re.compile(r"\bcornerstone\s+of\b", re.I)),
]

AI_CLICHE_PATTERNS_TR: List[Tuple[str, re.Pattern]] = [
    ("karmaşık etkileşim", re.compile(r"\bkarmaşık\s+(?:bir\s+)?etkileşim\w*", re.I)),
    ("zengin bir çeşitlilik", re.compile(r"\bzengin\s+(?:bir\s+)?çeşitlilik\w*", re.I)),
    ("kritik bir rol oynamaktadır", re.compile(r"\bkritik\s+(?:bir\s+)?rol\s+oynama\w*", re.I)),
    ("kapsamlı bir çerçeve", re.compile(r"\bkapsamlı\s+(?:bir\s+)?çerçeve\w*", re.I)),
    ("önemli ölçüde artırmıştır", re.compile(r"\bönemli\s+ölçüde\s+(?:artırm\w*|geliştirm\w*|katkı)", re.I)),
    ("derinlemesine incelemek", re.compile(r"\bderinlemesine\s+incel\w*", re.I)),
    ("ışık tutmaktadır", re.compile(r"\bışık\s+tutmakta\w*", re.I)),
    ("vazgeçilmez bir unsur", re.compile(r"\bvazgeçilmez\s+bir\s+(?:unsur\w*|parça\w*)", re.I)),
    ("çok yönlü", re.compile(r"\bçok\s+yönlü\s+bir\s+(?:yaklaşım|perspektif|yapı)", re.I)),
    ("bütüncül bir yaklaşım", re.compile(r"\bbütüncül\s+bir\s+yaklaşım\w*", re.I)),
    ("mihenk taşı", re.compile(r"\bmihenk\s+taşı\w*", re.I)),
    ("büyük önem taşımaktadır", re.compile(r"\bbüyük\s+önem\s+(?:taşımakta|arz\s+etmekte)\w*", re.I)),
]

# --------------------------------------------------------------------------- B. Human-Authorship Helpers
_VALID_DOUBLE_WORDS = {
    "had", "that", "is", "do", "so", "no", "ha", "bye", "blah",
    "yavaş", "adım", "tek", "birer", "ikişer", "uzun", "kısa", "ayrı", "çeşit", "farklı",
    "zaman", "yer", "üst", "alt", "yan", "iç", "koşa", "güle", "ağır", "ince", "derin",
}

_COMMON_SUBWORDS = {
    "able", "ably", "ally", "also", "anti", "area", "auto", "back", "base", "been", "best", "body",
    "book", "both", "call", "case", "code", "come", "cost", "data", "date", "days", "dead", "deal",
    "deep", "does", "done", "down", "each", "east", "easy", "edge", "else", "even", "ever", "face",
    "fact", "fall", "fast", "feel", "file", "fill", "find", "fine", "fire", "firm", "fish", "five",
    "flat", "flow", "food", "foot", "form", "four", "free", "from", "full", "fund", "game", "gave",
    "give", "goal", "goes", "gold", "gone", "good", "grow", "hair", "half", "hall", "hand", "hard",
    "have", "head", "hear", "heat", "held", "help", "here", "high", "hill", "hold", "hole", "home",
    "hope", "host", "hour", "huge", "idea", "into", "iron", "item", "join", "jump", "just", "keep",
    "kept", "kind", "king", "knew", "know", "lack", "lady", "laid", "lake", "land", "last", "late",
    "lead", "left", "less", "life", "lift", "like", "line", "link", "list", "live", "load", "loan",
    "lock", "long", "look", "lord", "lose", "loss", "lost", "love", "luck", "made", "mail", "main",
    "make", "male", "many", "mark", "mass", "mate", "math", "mean", "meat", "meet", "menu", "mere",
    "mesh", "mild", "mile", "milk", "mill", "mind", "mine", "miss", "mode", "mood", "moon", "more",
    "most", "move", "much", "must", "name", "near", "neck", "need", "news", "next", "nice", "nine",
    "node", "none", "noon", "norm", "nose", "note", "null", "once", "only", "onto", "open", "oral",
    "over", "pace", "pack", "page", "paid", "pain", "pair", "pale", "palm", "park", "part", "pass",
    "past", "path", "peak", "pick", "pink", "pipe", "plan", "play", "plot", "plug", "plus", "poem",
    "poet", "pole", "poll", "pond", "pool", "poor", "port", "pose", "post", "pour", "pray", "prep",
    "pull", "pure", "push", "race", "rail", "rain", "rank", "rare", "rate", "read", "real", "rear",
    "rely", "rent", "rest", "rice", "rich", "ride", "ring", "rise", "risk", "road", "rock", "role",
    "roll", "roof", "room", "root", "rope", "rose", "rule", "rush", "ruth", "safe", "said", "sake",
    "sale", "salt", "same", "sand", "save", "seat", "seed", "seek", "seem", "seen", "self", "sell",
    "send", "sent", "sept", "sets", "ship", "shop", "shot", "show", "shut", "sick", "side", "sign",
    "site", "size", "skin", "slip", "slow", "snow", "soft", "soil", "sold", "sole", "some", "song",
    "soon", "sort", "soul", "spot", "star", "stay", "step", "stop", "such", "suit", "sure", "take",
    "tale", "talk", "tall", "tank", "tape", "task", "team", "tech", "tell", "tend", "term", "test",
    "text", "than", "that", "them", "then", "they", "thin", "this", "thus", "tide", "tied", "tier",
    "till", "time", "tiny", "told", "toll", "tone", "took", "tool", "tops", "torn", "tour", "town",
    "tree", "trip", "true", "tune", "turn", "twin", "type", "unit", "upon", "used", "user", "uses",
    "vary", "vast", "very", "vice", "view", "vote", "wage", "wait", "wake", "walk", "wall", "want",
    "ward", "warm", "warn", "wash", "wave", "ways", "weak", "wear", "week", "well", "went", "were",
    "west", "what", "when", "whom", "wide", "wife", "wild", "will", "wind", "wine", "wing", "wire",
    "wise", "wish", "with", "wood", "word", "wore", "work", "worm", "worn", "wrap", "yard", "yeah",
    "year", "your", "zero", "zone", "state", "water", "light", "point", "order", "other", "after",
    "there", "where", "under", "first", "thing", "their", "which", "would", "about", "these", "those",
    "field", "space", "group", "level", "model", "value", "table", "paper", "limit", "bound", "phase",
    "olan", "olarak", "için", "daha", "gibi", "kadar", "sonra", "önce", "üzere", "ancak", "böyle",
}

_KNOWN_CAMEL_BRANDS = {
    "latex", "bibtex", "xelatex", "pdflatex", "lualatex", "tikz", "pymupdf", "javascript",
    "typescript", "github", "gitlab", "openai", "chatgpt", "deepmind", "huggingface", "powerpoint",
    "fastapi", "wordpress", "youtube", "linkedin", "macos", "iphone", "ipad", "arxiv", "biorxiv",
    "medrxiv", "chemrxiv", "onedrive", "sharepoint", "tensorflow", "pytorch", "autograd", "numpy",
    "scipy", "matplotlib", "soundfile", "rapidocr", "onnxruntime", "comfyui", "midjourney",
    "devito", "dewitt", "mcbride", "mcgraw", "mclaughlin", "macarthur", "mackenzie", "fitzpatrick",
    "schwarzschild", "minkowski", "ads/cft",
}

_PARALLEL_CONNECTORS = {"by", "after", "to", "and", "or", "vs", "upon", "over", "ve", "ile", "veya"}

_ECHO_STOPWORDS = {
    "therefore", "furthermore", "moreover", "however", "nevertheless", "consequently", "otherwise",
    "accordingly", "meanwhile", "something", "everything", "anything", "different", "important",
    "following", "including", "particular", "especially", "respectively", "bununla", "birlikte",
    "tarafından", "arasında", "üzerinde", "hakkında", "dolayısıyla", "özellikle",
}

_VOWELS_RE = re.compile(r"[aeiouyAEIOUYöüıİÖÜ]")
_OCR_STRAY_SYM_RE = re.compile(r"[~«»°•·¬¦<>|\\`]")
_OCR_BROKEN_TOK_RE = re.compile(
    r"[A-Za-z][;:!~«»°•><|][A-Za-z]|[a-z]{2,}[0-9][a-z]{2,}|[A-Za-z]\.[A-Za-z]{2,}\.[A-Za-z]"
)
_VALID_START_3CONS = ("str", "spr", "spl", "scr", "shr", "thr", "sch", "chr", "phr", "sph")

# Token match with positions for prose scanning
_PROSE_TOKEN_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü][A-Za-zÇĞİÖŞÜçğıöşü0-9'-]{1,40}")
_FUSED_CAMEL_RE = re.compile(r"\b([a-zçğıöşü]{4,})([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü]{1,24})\b")
_SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]{25,450}[.!?]")

# Citation / arXiv patterns
_ARXIV_TAG_RE = re.compile(r"\b(arXiv|arxiv|ArXiv|ARXIV)\s*:\s*([0-9]{4}[.,][0-9]{4,5}|[a-z-]+/\s*[0-9]{7})", re.M)
_ARXIV_COMMA_ID_RE = re.compile(r"\b(?:arXiv|arxiv)\s*:\s*[0-9]{4},[0-9]{4,5}\b")
_ARXIV_SPACE_ID_RE = re.compile(r"\b(?:arXiv|arxiv)\s*:\s+[0-9]{4}\.[0-9]{4,5}\b|\b(?:arXiv|arxiv)\s*:[a-z-]+/\s+[0-9]{7}\b")
_CITATION_SPACE_QUIRK_RE = re.compile(r"\[\s+\d+(?:\s*,\s*\d+)*\]|\[\d+\s+,\s*\d+\]|\\cite\{[^}]+\}|\b(?:et\s+al)\s+(?=[A-Z0-9(\[])")


def _is_ocr_garble_window(text: str, start: int, end: int, pad: int = 55) -> bool:
    """Detect whether the surrounding text window is heavily corrupted by scanner/OCR noise."""
    w0 = max(0, start - pad)
    w1 = min(len(text), end + pad)
    win = text[w0:w1]
    if not win:
        return False

    # 1. Stray scanner symbols (~, «, °, •, ·, >, <, |, \)
    if len(_OCR_STRAY_SYM_RE.findall(win)) >= 2:
        return True

    # 2. Broken mid-word punctuation or digits inside words (e.g. "dCJ:etfbcd", "4d9inotio9", "1.e1;ter")
    if len(_OCR_BROKEN_TOK_RE.findall(win)) >= 2:
        return True

    # 3. Direct attachment of broken punctuation right before/after the matched token (e.g. "ohltTiai:d")
    if end < len(text) - 1 and text[end] in ":;.,!~" and text[end + 1].isalpha():
        return True
    if start > 1 and text[start - 1] in ":;.,!~" and text[start - 2].isalpha():
        return True

    # 4. High ratio of non-standard/noisy tokens in local window
    toks = re.findall(r"\S+", win)
    if len(toks) >= 5:
        weird_toks = 0
        for tk in toks:
            clean_tk = tk.strip("()[]{}.,:;\"'!?")
            if not clean_tk:
                continue
            if _OCR_BROKEN_TOK_RE.search(clean_tk) or _OCR_STRAY_SYM_RE.search(tk):
                weird_toks += 1
            elif re.match(r"^[a-z]{2,}[A-Z]{2,}[a-z]*$", clean_tk) and clean_tk.lower() not in _KNOWN_CAMEL_BRANDS:
                weird_toks += 1
        if weird_toks / len(toks) >= 0.22:
            return True

    return False


def _looks_like_ocr_fused_token(prefix: str, suffix: str) -> bool:
    """Filter out obvious OCR garble tokens (e.g. 'ctfeOU', 'stolJs', 'ohltTiai') from fused_typo hits."""
    # Both halves of a genuine fused word should contain at least one vowel (unless suffix is a known acronym)
    known_short_acronyms = {"GR", "UV", "IR", "AI", "ML", "QFT", "CFT", "PDF", "OCR", "LLM", "FFT", "ELA", "TR", "EN"}
    if not _VOWELS_RE.search(prefix):
        return True
    if not _VOWELS_RE.search(suffix) and suffix not in known_short_acronyms:
        return True

    # Reject impossible 3-consonant word starts (like "ctfe") unless common English clusters
    low_p = prefix.lower()
    if re.match(r"^[bcdfghjklmnpqrstvwxyz]{3,}", low_p) and not low_p.startswith(_VALID_START_3CONS):
        return True
    # Reject 4+ consecutive consonants anywhere inside prefix or suffix
    if re.search(r"[bcdfghjklmnpqrstvwxyz]{4,}", low_p):
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxyz]{4,}", suffix.lower()):
        return True

    # Reject random short all-caps 2-letter OCR suffix like "ctfeOU" unless known acronym
    if len(suffix) == 2 and suffix.isupper() and suffix not in known_short_acronyms:
        return True

    return False


def _location_for_offset(
    offset: int,
    page_starts: Optional[Sequence[int]],
    section_spans: Optional[Sequence[Tuple[int, int]]],
    unit: str = "page",
) -> dict:
    """Resolve character offset to 1-based page/slide number (when available) + 1-based section index."""
    page_no: Optional[int] = None
    if page_starts:
        page_no = max(1, bisect.bisect_right(page_starts, max(0, offset)))
    sec_no: int = 1
    if section_spans:
        for idx, (s0, s1) in enumerate(section_spans, start=1):
            if s0 <= offset <= s1:
                sec_no = idx
                break
            if offset > s1:
                sec_no = idx
    if page_no is not None:
        badge = L(
            f"{'Slayt' if unit == 'slide' else 'Sayfa'} {page_no}",
            f"{'Slide' if unit == 'slide' else 'Page'} {page_no}",
        )
    else:
        badge = L(f"Bölüm {sec_no}", f"Section {sec_no}")
    return {
        "page": page_no,
        "section": sec_no,
        "unit": unit if page_no is not None else "section",
        "badge": badge,
    }


def _clean_quote(text: str, start: int, end: int, pad: int = 55) -> str:
    q0 = max(0, start - pad)
    q1 = min(len(text), end + pad)
    while q0 > 0 and q0 > start - pad - 15 and not text[q0].isspace():
        q0 -= 1
    while q1 < len(text) and q1 < end + pad + 15 and not text[q1].isspace():
        q1 += 1
    snippet = re.sub(r"\s+", " ", text[q0:q1]).strip()
    prefix = "…" if q0 > 0 else ""
    suffix = "…" if q1 < len(text) else ""
    return f"{prefix}{snippet}{suffix}"


def _find_references_cutoff(text: str) -> int:
    """Find character offset where Bibliography/References section begins (if near the last 40% of doc)."""
    matches = list(
        re.finditer(
            r"(?:^|\n)\s*(?:\d+\.?\s*|[IVX]+\.?\s*)?(?:References|Bibliography|Works\s+Cited|Kaynakça|Kaynaklar)\s*(?:\n|$)",
            text,
            re.I,
        )
    )
    if matches:
        last = matches[-1]
        if last.start() >= len(text) * 0.45:
            return last.start()
    return len(text)


# --------------------------------------------------------------------------- A. AI Cliché Scanner
def scan_ai_cliches(
    text: str,
    page_starts: Optional[Sequence[int]] = None,
    section_spans: Optional[Sequence[Tuple[int, int]]] = None,
    unit: str = "page",
    max_items: int = 18,
) -> List[dict]:
    findings: List[dict] = []
    seen_spans: List[int] = []
    all_patterns = [
        *[(p, rx, "en") for p, rx in AI_CLICHE_PATTERNS_EN],
        *[(p, rx, "tr") for p, rx in AI_CLICHE_PATTERNS_TR],
    ]
    raw_matches = []
    for canonical, rx, lang in all_patterns:
        for m in rx.finditer(text):
            raw_matches.append((m.start(), m.end(), m.group(0), canonical, lang))

    raw_matches.sort(key=lambda x: x[0])
    for s, e, matched_str, canonical, _lang in raw_matches:
        if any(abs(s - prev) < 12 for prev in seen_spans):
            continue
        seen_spans.append(s)
        loc = _location_for_offset(s, page_starts, section_spans, unit=unit)
        findings.append({
            "kind": "ai_cliche",
            "phrase": matched_str,
            "canonical": canonical,
            "char_start": s,
            "char_end": e,
            "quote": _clean_quote(text, s, e, pad=55),
            "category": L("LLM Akademik Kalıp / Parlatma İzi", "LLM Cliché / Polishing Signature"),
            **loc,
        })
        if len(findings) >= max_items:
            break
    return findings


# --------------------------------------------------------------------------- B. Human Counter-Evidence Scanner
def scan_human_artifacts(
    text: str,
    page_starts: Optional[Sequence[int]] = None,
    section_spans: Optional[Sequence[Tuple[int, int]]] = None,
    unit: str = "page",
    max_items: int = 18,
) -> List[dict]:
    findings: List[dict] = []
    seen_positions: List[int] = []
    ref_cutoff = _find_references_cutoff(text)

    def _add(pos_s: int, pos_e: int, subtype: str, cat_tr: str, cat_en: str, highlight: str, pad: int = 52):
        if any(abs(pos_s - p) < 28 for p in seen_positions):
            return
        seen_positions.append(pos_s)
        loc = _location_for_offset(pos_s, page_starts, section_spans, unit=unit)
        findings.append({
            "kind": "human_artifact",
            "subtype": subtype,
            "phrase": highlight[:90],
            "char_start": pos_s,
            "char_end": pos_e,
            "quote": _clean_quote(text, pos_s, pos_e, pad=pad),
            "category": L(cat_tr, cat_en),
            **loc,
        })

    # ---- B1. Accidental duplicate words, stem/suffix stutters, fused typos, short-window echoes
    prose_text = text[:ref_cutoff]
    tokens = [(m.group(0), m.start(), m.end()) for m in _PROSE_TOKEN_RE.finditer(prose_text)]

    for i in range(len(tokens) - 1):
        w1, s1, e1 = tokens[i]
        w2, s2, e2 = tokens[i + 1]
        between = prose_text[e1:s2]

        # Only inspect truly adjacent words separated solely by spaces/single newline (no punctuation/math)
        if between.strip() == "" and "\n\n" not in between and len(between) <= 3:
            lw1, lw2 = w1.lower(), w2.lower()

            # (1a) Exact immediate word duplication ("the the", "from from")
            if lw1 == lw2 and len(lw1) >= 2 and lw1 not in _VALID_DOUBLE_WORDS and lw1.isalpha():
                if not _is_ocr_garble_window(prose_text, s1, e2):
                    _add(
                        s1, e2, "duplicate_word",
                        "Tekrarlayan Kelime Hatası (İnsan Düzeltme İzi)",
                        "Accidental Duplicate Word Typo",
                        f"{w1} {w2}",
                    )
                continue

            # (1b) Suffix / prefix stutter typo ("quantum antum", "asymptotically totically")
            if (
                len(lw1) >= 6
                and len(lw2) >= 4
                and lw1 != lw2
                and lw1.isalpha()
                and lw2.isalpha()
                and (lw1.endswith(lw2) or lw1.startswith(lw2))
                and lw2 not in _COMMON_SUBWORDS
            ):
                if not _is_ocr_garble_window(prose_text, s1, e2):
                    _add(
                        s1, e2, "stutter_typo",
                        "Kısmi Hece/Kök Tekrarı Yazım Hatası",
                        "Truncated Word-Stem Stutter Typo",
                        f"{w1} {w2}",
                    )
                continue

        # (1c) Short-window clumsy content-word echo ("observations coming from observations")
        if len(w1) >= 8 and w1.isalpha() and w1.islower() and w1.lower() not in _ECHO_STOPWORDS:
            for gap in (2, 3):
                if i + gap >= len(tokens):
                    break
                wk, sk, ek = tokens[i + gap]
                span_between = prose_text[e1:sk]
                if (
                    wk.lower() == w1.lower()
                    and ek - s1 <= 65
                    and not any(ch in span_between for ch in ".!?;:\n,()[]{}")
                ):
                    if gap == 2 and tokens[i + 1][0].lower() in _PARALLEL_CONNECTORS:
                        continue
                    if not _is_ocr_garble_window(prose_text, s1, ek):
                        _add(
                            s1, ek, "short_window_echo",
                            "Kısa Mesafede Organik Kelime Tekrarı",
                            "Short-Window Revision Word Echo",
                            prose_text[s1:ek],
                        )
                    break

    # (1d) Missing-space fused camelCase typo in prose ("rotatingAdS", "horizonOf")
    # Guarded against scanner/OCR garble (e.g. "ctfeOU", "stolJs", "ohltTiai")
    for m in _FUSED_CAMEL_RE.finditer(prose_text):
        full_tok = m.group(0)
        prefix, suffix = m.group(1), m.group(2)
        if full_tok.lower() in _KNOWN_CAMEL_BRANDS:
            continue
        c_before = prose_text[m.start() - 1] if m.start() > 0 else " "
        c_after = prose_text[m.end()] if m.end() < len(prose_text) else " "
        if c_before in "_./\\(@" or c_after in "(_/\\":
            continue
        if _looks_like_ocr_fused_token(prefix, suffix):
            continue
        if _is_ocr_garble_window(prose_text, m.start(), m.end()):
            continue
        _add(
            m.start(), m.end(), "fused_typo",
            "Boşluk Unutulmuş Bitişik Yazım Hatası",
            "Missing-Space Fused Word Typo",
            full_tok,
        )

    # ---- B2. Near-duplicate adjacent sentences (Jaccard > 0.75 — copy-paste draft revision artifact)
    sents = [(m.group(0).strip(), m.start(), m.end()) for m in _SENTENCE_SPAN_RE.finditer(prose_text)]
    for i in range(len(sents) - 1):
        st1, s1, e1 = sents[i]
        st2, s2, e2 = sents[i + 1]
        if s2 - e1 > 40:
            continue
        toks1 = {w.lower() for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3,}", st1)}
        toks2 = {w.lower() for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]{3,}", st2)}
        if len(toks1) >= 6 and len(toks2) >= 6:
            union = len(toks1 | toks2)
            jacc = len(toks1 & toks2) / float(union) if union else 0.0
            if jacc > 0.75:
                _add(
                    s1, e2, "near_duplicate_sentence",
                    f"Ardışık İkiz Taslak Cümlesi (Jaccard %{jacc * 100:.0f})",
                    f"Near-Duplicate Adjacent Revision Sentences (Jaccard {jacc * 100:.0f}%)",
                    st1[:70] + " …",
                    pad=20,
                )

    # ---- B3. Reference & citation formatting inconsistencies
    arxiv_matches = list(_ARXIV_TAG_RE.finditer(text))
    if arxiv_matches:
        by_case: Dict[str, Tuple[int, int, str]] = {}
        for m in arxiv_matches:
            tag = m.group(1)
            if tag not in by_case:
                by_case[tag] = (m.start(), m.end(), m.group(0))
        if len(by_case) >= 2:
            variants = sorted(by_case.keys())
            non_std = next((k for k in variants if k != "arXiv"), variants[0])
            ps, pe, matched = by_case[non_std]
            _add(
                ps, pe, "citation_inconsistency",
                f"Kaynakça Büyük/Küçük Harf Tutarsızlığı ({' vs '.join(variants)})",
                f"Mixed Citation Casing Inconsistency ({' vs '.join(variants)})",
                matched,
            )

    for m in _ARXIV_COMMA_ID_RE.finditer(text):
        _add(
            m.start(), m.end(), "arxiv_comma_typo",
            "arXiv Numarasında Nokta Yerine Virgül Hatası",
            "Comma Instead of Period Inside arXiv Identifier",
            m.group(0),
        )

    for m in _ARXIV_SPACE_ID_RE.finditer(text):
        _add(
            m.start(), m.end(), "arxiv_spacing_quirk",
            "arXiv Kimliğinde Tutarsız Boşluk Biçimi",
            "Inconsistent Whitespace Inside arXiv Identifier",
            m.group(0),
        )

    for m in _CITATION_SPACE_QUIRK_RE.finditer(text):
        if not _is_ocr_garble_window(text, m.start(), m.end()):
            _add(
                m.start(), m.end(), "citation_formatting_quirk",
                "Elle Düzenlenmiş Atıf / Kaynakça Biçim Kusuru",
                "Manual Citation / Reference Formatting Quirk",
                m.group(0),
            )

    findings.sort(key=lambda x: x["char_start"])
    return findings[:max_items]


# --------------------------------------------------------------------------- C. Section Style-Shift Diagnosis
_ROLE_HEADINGS = [
    ("abstract", re.compile(r"(?:^|\n)\s*(?:Abstract|Özet|ÖZET|ABSTRACT)\b", re.M)),
    ("acknowledgements", re.compile(r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:Acknowledg(?:e)?ments?|Teşekkür(?:ler)?)\b", re.I | re.M)),
    ("conclusion", re.compile(r"(?:^|\n)\s*(?:\d+\.?\s*|[IVX]+\.?\s*)?(?:Conclusions?|Summary\s+and\s+Discussions?|Discussions?\s+and\s+Conclusions?|Sonuç(?:lar)?|Tartışma\s+ve\s+Sonuç)\b", re.I | re.M)),
    ("introduction", re.compile(r"(?:^|\n)\s*(?:1\.?\s*|I\.?\s*)?(?:Introduction|Giriş)\b", re.I | re.M)),
]


def classify_section_roles(text: str, chunks: List[dict]) -> Dict[int, str]:
    """Assign each chunk index (0-based) to `abstract`, `introduction`, `body`, `conclusion`, `acknowledgements`, or `references`."""
    n = len(chunks)
    if n == 0:
        return {}
    ref_cutoff = _find_references_cutoff(text)

    heading_locs: Dict[str, int] = {}
    for role, rx in _ROLE_HEADINGS:
        matches = list(rx.finditer(text[:ref_cutoff]))
        if not matches:
            continue
        if role in ("abstract", "introduction"):
            if matches[0].start() <= max(4500, len(text) * 0.35):
                heading_locs[role] = matches[0].start()
        else:
            if matches[-1].start() >= len(text) * 0.35:
                heading_locs[role] = matches[-1].start()

    roles: Dict[int, str] = {}
    for idx, ch in enumerate(chunks):
        c0 = ch.get("char_start", 0)
        c1 = ch.get("char_end", c0)
        seg_low = (ch.get("text") or ch.get("excerpt") or "").lower()
        if c0 >= ref_cutoff or ch.get("is_reference_section"):
            roles[idx] = "references"
            continue
        if "acknowledg" in seg_low or "teşekkür" in seg_low:
            roles[idx] = "acknowledgements"
            continue
        if "abstract" in heading_locs and c0 <= heading_locs["abstract"] + 1600 and idx == 0:
            roles[idx] = "abstract"
            continue
        if idx == 0 and n >= 4 and ("abstract" in seg_low[:120] or "özet" in seg_low[:120]):
            roles[idx] = "abstract"
            continue
        if "conclusion" in heading_locs and c1 > heading_locs["conclusion"]:
            conc_pos = heading_locs["conclusion"]
            if c0 >= conc_pos - 250 or (c1 - conc_pos) >= 0.40 * max(1, c1 - c0):
                roles[idx] = "conclusion"
                continue
        if "introduction" in heading_locs and c0 >= heading_locs["introduction"] - 100 and idx <= max(1, n // 5):
            roles[idx] = "introduction"
            continue
        roles[idx] = "body"
    return roles


def diagnose_style_shift(
    text: str,
    chunks: List[dict],
    ai_cliches: List[dict],
    human_artifacts: List[dict],
    overall_ai_pct: Optional[float],
) -> dict:
    """Compare Abstract/Intro/Conclusion/Acknowledgements vs. Body to distinguish full-AI from AI polishing."""
    roles = classify_section_roles(text, chunks)
    by_role: Dict[str, List[float]] = {
        "abstract": [], "introduction": [], "body": [], "conclusion": [], "acknowledgements": [],
    }
    for idx, ch in enumerate(chunks):
        r = roles.get(idx, "body")
        ch["structural_role"] = r
        if r in by_role and ch.get("ai_probability") is not None:
            by_role[r].append(float(ch["ai_probability"]))

    def _avg(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 1) if vals else None

    abs_avg = _avg(by_role["abstract"])
    intro_avg = _avg(by_role["introduction"])
    body_avg = _avg(by_role["body"])
    conc_avg = _avg(by_role["conclusion"])
    ack_avg = _avg(by_role["acknowledgements"])

    framing_vals = by_role["abstract"] + by_role["conclusion"] + by_role["acknowledgements"]
    if not framing_vals and len(chunks) >= 5:
        non_ref = [float(ch["ai_probability"]) for i, ch in enumerate(chunks) if roles.get(i) != "references" and ch.get("ai_probability") is not None]
        if len(non_ref) >= 5:
            framing_vals = [non_ref[0], non_ref[-1]]
            if not by_role["body"]:
                by_role["body"] = non_ref[1:-1]
                body_avg = _avg(by_role["body"])

    framing_avg = _avg(framing_vals)

    framing_cliches = sum(
        1 for c in ai_cliches
        if roles.get(c["section"] - 1) in ("abstract", "introduction", "conclusion", "acknowledgements")
    )
    n_cliches = len(ai_cliches)
    n_human = len(human_artifacts)
    ov = overall_ai_pct if overall_ai_pct is not None else 50.0

    # Detect "Human core body + AI language polishing in Abstract/Conclusion/Acknowledgements"
    polishing_shift = False
    if body_avg is not None and framing_avg is not None:
        if body_avg < 52.0 and (framing_avg - body_avg >= 14.0 or (framing_avg >= 55.0 and n_human >= 1)):
            polishing_shift = True
    if not polishing_shift and (body_avg or ov) < 55.0 and n_cliches >= 2 and n_human >= 1:
        polishing_shift = True
    if not polishing_shift and framing_cliches >= 1 and n_human >= 2 and (body_avg is None or body_avg < 58.0):
        polishing_shift = True
    if (
        not polishing_shift
        and framing_cliches >= 2
        and n_human >= 3
        and (ov < 60.0 or (framing_avg is not None and body_avg is not None and framing_avg - body_avg >= 10.0))
    ):
        polishing_shift = True

    if polishing_shift:
        pattern = "human_with_ai_polish"
        headline = L(
            "İnsan yazımı gövde + Özet/Sonuç bölümlerinde AI dil düzeltmesi (polishing) izi",
            "Human-written core body + AI language polishing trace in Abstract/Conclusion",
        )
        b_txt_tr = f"Gövde ortalaması %{body_avg}" if body_avg is not None else f"Genel skor %{ov:.1f}"
        f_txt_tr = f", Özet/Sonuç/Teşekkür ortalaması %{framing_avg}" if framing_avg is not None else ""
        b_txt_en = f"Core body avg {body_avg}%" if body_avg is not None else f"Overall score {ov:.1f}%"
        f_txt_en = f", Abstract/Conclusion/Ack avg {framing_avg}%" if framing_avg is not None else ""
        explanation = L(
            f"{b_txt_tr}{f_txt_tr}. Metinde {n_human} organik insan yazımı/düzeltme kusuru ile birlikte "
            f"{n_cliches} adet LLM akademik parlatma kalıbı bir arada saptandı; bu örüntü sıfırdan AI üretiminden "
            "ziyade insan araştırması üzerine dil düzeltmesi (AI polishing) yapıldığına işaret eder.",
            f"{b_txt_en}{f_txt_en}. Detected {n_human} organic human revision/formatting artifacts alongside "
            f"{n_cliches} LLM academic polishing phrases—characteristic of human-authored work edited or polished with an LLM.",
        )
    elif ov >= 65.0 and n_human == 0:
        pattern = "mostly_ai"
        headline = L(
            "Belge genelinde tutarlı yüksek AI üretim örüntüsü",
            "Consistent AI-generation signature across sections",
        )
        explanation = L(
            f"Bölümler boyunca düşük şaşkınlık sinyali (%{ov:.1f}) ve {n_cliches} adet LLM kalıp ifadesi saptandı; "
            "organik insan taslak/yazım kusuruna rastlanmadı.",
            f"Sustained high neural AI probability ({ov:.1f}%) and {n_cliches} LLM signature phrases across sections, "
            "with zero organic human revision artifacts detected.",
        )
    elif ov < 38.0 and n_cliches <= 1:
        pattern = "mostly_human"
        headline = L(
            "Belge genelinde tutarlı doğal insan yazımı örüntüsü",
            "Consistent natural human authorship across sections",
        )
        explanation = L(
            f"Düşük nöral AI olasılığı (%{ov:.1f}) ve {n_human} adet doğal insan yazımı/biçim izi saptandı; "
            "Özet veya Sonuç bölümlerinde belirgin AI parlatma sıçraması görülmedi.",
            f"Low neural AI probability ({ov:.1f}%) with {n_human} organic human authorship cues and no "
            "AI-polishing spike in Abstract or Conclusion.",
        )
    else:
        pattern = "hybrid_mixed"
        headline = L(
            "Bölümler arası hibrit / kısmi AI destekli yazım örüntüsü",
            "Hybrid / partially AI-assisted writing pattern across sections",
        )
        explanation = L(
            f"Genel AI olasılığı %{ov:.1f}; belgede {n_cliches} adet LLM kalıp ifadesi ve {n_human} adet "
            "insan yazımı/düzenleme izi birlikte bulundu.",
            f"Overall AI probability {ov:.1f}%, combining {n_cliches} LLM cliché markers and {n_human} "
            "human revision/formatting cues across sections.",
        )

    return {
        "pattern": pattern,
        "headline": headline,
        "explanation": explanation,
        "structural_averages": {
            "abstract_ai_pct": abs_avg,
            "introduction_ai_pct": intro_avg,
            "body_ai_pct": body_avg,
            "conclusion_ai_pct": conc_avg,
            "acknowledgements_ai_pct": ack_avg,
            "framing_ai_pct": framing_avg,
        },
    }


def extract_forensic_evidence(
    text: str,
    chunks: List[dict],
    overall_ai_pct: Optional[float],
    page_starts: Optional[Sequence[int]] = None,
    unit: str = "page",
) -> dict:
    """Run full explainable forensic evidence extraction in <50ms CPU time."""
    section_spans = [(c.get("char_start", 0), c.get("char_end", 0)) for c in chunks]
    ai_cliches = scan_ai_cliches(text, page_starts=page_starts, section_spans=section_spans, unit=unit)
    human_artifacts = scan_human_artifacts(text, page_starts=page_starts, section_spans=section_spans, unit=unit)
    style_shift = diagnose_style_shift(text, chunks, ai_cliches, human_artifacts, overall_ai_pct)
    return {
        "ai_cliches": ai_cliches,
        "ai_cliche_count": len(ai_cliches),
        "human_artifacts": human_artifacts,
        "human_artifact_count": len(human_artifacts),
        "style_shift": style_shift,
    }