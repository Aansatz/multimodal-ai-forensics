"""Hybrid Document & Presentation Forensics (`/analyze/document` and `/analyze/pdf`).

Supports `.pdf` (PyMuPDF), `.pptx` (python-pptx), `.docx` (python-docx), `.txt`, `.md`:
  1) Extracts structured text (slide titles, bullets, tables, speaker notes for `.pptx`;
     paragraphs & tables for `.docx`; page-indexed text for `.pdf`).
  2) Inspects XML / container metadata (`docProps/core.xml`, `docProps/app.xml`, `docProps/custom.xml`,
     PDF Info/XMP) for AI presentation & document builders (`Gamma`, `Tome`, `Canva`, `Beautiful.ai`,
     `SlidesAI`, `Decktopus`, `Plus AI`, `MagicSlides`, `Presentations.ai`, `Copilot`, etc.).
  3) Extracts embedded images from `.pptx`, `.pdf`, and `.docx` (up to 6 in Fast Mode, all in
     Max Accuracy Mode), runs `image_forensics.analyze_image` on each, and returns an
     `embedded_images` summary card with thumbnails + FFT heatmaps + AI verdicts.
"""
from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import re
import time
import zipfile
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from analyzers import image_forensics, text_forensics
from core import calibration, config, latex_cleaner
from core.i18n import BADGES, MODE_NAMES, L, warning_payload
from core.model_manager import AnalysisTimeoutError, CancelledError, check_deadline, manager

log = logging.getLogger("analyzers.document")

ProgressCb = Callable[[int, int, str], None]
CancelCb = Callable[[], bool]

ALLOWED_DOC_EXTS = {".pdf", ".pptx", ".docx", ".tex", ".latex", ".txt", ".md", ".markdown"}

AI_BUILDER_SIGNATURES = [
    ("gamma", "Gamma App"),
    ("gamma.app", "Gamma App"),
    ("tome", "Tome AI"),
    ("tome.app", "Tome AI"),
    ("canva", "Canva"),
    ("beautiful.ai", "Beautiful.ai"),
    ("slidesai", "SlidesAI"),
    ("decktopus", "Decktopus AI"),
    ("magicslides", "MagicSlides"),
    ("presentations.ai", "Presentations.AI"),
    ("plusai", "Plus AI"),
    ("plusdocs", "Plus AI"),
    ("simplified", "Simplified AI"),
    ("pitch.com", "Pitch"),
    ("chatgpt", "ChatGPT"),
    ("openai", "OpenAI"),
    ("claude", "Claude"),
    ("copilot", "Microsoft Copilot"),
]


def _make_thumbnail_b64(raw_bytes: bytes, max_side: int = 220) -> Optional[str]:
    try:
        im = Image.open(io.BytesIO(raw_bytes))
        im.load()
        if min(im.width, im.height) < 64:
            return None  # skip tiny decorative icons / bullets
        thumb = im.convert("RGB")
        thumb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _scan_xml_zip_metadata(data: bytes) -> Tuple[Dict[str, str], List[dict]]:
    """Inspect OOXML (.pptx / .docx) `docProps/*.xml` and presentation XML for builder signatures."""
    fields: Dict[str, str] = {}
    builder_hits: List[dict] = []
    seen = set()
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            xml_targets = [
                n for n in zf.namelist()
                if n.startswith("docProps/") or n in ("ppt/presentation.xml", "word/settings.xml", "[Content_Types].xml")
            ]
            for name in xml_targets:
                raw_xml = zf.read(name).decode("utf-8", errors="ignore")
                low = raw_xml.lower()
                for needle, label in AI_BUILDER_SIGNATURES:
                    if needle in low and label not in seen:
                        seen.add(label)
                        builder_hits.append({"builder": label, "keyword": needle, "source": name})
    except Exception:
        pass
    return fields, builder_hits


def _extract_pptx(data: bytes) -> Tuple[str, List[int], dict, List[dict]]:
    """Return `(joined_text, slide_char_starts, doc_meta, raw_embedded_images)`."""
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    prs = Presentation(io.BytesIO(data))
    _, xml_hits = _scan_xml_zip_metadata(data)

    cp = prs.core_properties
    props = {
        k: str(getattr(cp, k, "") or "").strip()[:160]
        for k in ("author", "title", "subject", "Last_modified_by", "last_modified_by", "comments", "category")
        if getattr(cp, k, None)
    }
    prop_blob = " ".join(props.values()).lower()
    seen_b = {h["builder"] for h in xml_hits}
    for needle, label in AI_BUILDER_SIGNATURES:
        if needle in prop_blob and label not in seen_b:
            seen_b.add(label)
            xml_hits.append({"builder": label, "keyword": needle, "source": "core_properties"})

    parts: List[str] = []
    slide_starts: List[int] = []
    pos = 0
    raw_images: List[dict] = []
    seen_hashes = set()

    def _collect_shape(shape, slide_no: int, chunk_lines: List[str]):
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            for sub in shape.shapes:
                _collect_shape(sub, slide_no, chunk_lines)
            return
        if getattr(shape, "has_text_frame", False):
            for para in shape.text_frame.paragraphs:
                t = para.text.strip()
                if t:
                    chunk_lines.append(t)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    chunk_lines.append(" | ".join(cells))
        if (shape.shape_type == MSO_SHAPE_TYPE.PICTURE or hasattr(shape, "image")) and len(raw_images) < 12:
            try:
                blob = shape.image.blob
                digest = hashlib.sha1(blob).hexdigest()
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    raw_images.append({
                        "location_type": "slide",
                        "location": slide_no,
                        "filename": getattr(shape.image, "filename", f"slide_{slide_no}.png"),
                        "bytes": blob,
                    })
            except Exception:
                pass

    n_slides = len(prs.slides)
    notes_count = 0
    for idx, slide in enumerate(prs.slides, start=1):
        lines: List[str] = []
        if slide.shapes.title and slide.shapes.title.text.strip():
            lines.append(slide.shapes.title.text.strip())
        for shp in slide.shapes:
            if shp == slide.shapes.title:
                continue
            _collect_shape(shp, idx, lines)
        if getattr(slide, "has_notes_slide", False):
            try:
                nt = slide.notes_slide.notes_text_frame.text.strip()
                if nt:
                    notes_count += 1
                    lines.append(nt)
            except Exception:
                pass

        slide_text = "\n".join(lines).replace("\r\n", "\n").strip()
        if slide_text and pos > 0:
            pos += 2
        slide_starts.append(pos)
        if slide_text:
            parts.append(slide_text)
            pos += len(slide_text)

    joined = "\n\n".join(parts)
    meta = {
        "format": "pptx",
        "pages": n_slides,
        "unit": "slide",
        "speaker_notes_slides": notes_count,
        "properties": props,
        "ai_builder_signatures": xml_hits,
        "characters": len(joined),
    }
    return joined, slide_starts, meta, raw_images


def _extract_docx(data: bytes) -> Tuple[str, List[int], dict, List[dict]]:
    import docx

    document = docx.Document(io.BytesIO(data))
    _, xml_hits = _scan_xml_zip_metadata(data)

    cp = document.core_properties
    props = {
        k: str(getattr(cp, k, "") or "").strip()[:160]
        for k in ("author", "title", "subject", "last_modified_by", "comments", "category")
        if getattr(cp, k, None)
    }
    prop_blob = " ".join(props.values()).lower()
    seen_b = {h["builder"] for h in xml_hits}
    for needle, label in AI_BUILDER_SIGNATURES:
        if needle in prop_blob and label not in seen_b:
            seen_b.add(label)
            xml_hits.append({"builder": label, "keyword": needle, "source": "core_properties"})

    blocks: List[str] = []
    for p in document.paragraphs:
        t = p.text.strip()
        if t:
            blocks.append(t)
    table_count = len(document.tables)
    for tbl in document.tables:
        for row in tbl.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    # Extract embedded media from word/media/*
    raw_images: List[dict] = []
    seen_hashes = set()
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            media = [n for n in zf.namelist() if n.startswith("word/media/")]
            for i, mname in enumerate(media, start=1):
                blob = zf.read(mname)
                digest = hashlib.sha1(blob).hexdigest()
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    raw_images.append({
                        "location_type": "media",
                        "location": i,
                        "filename": os.path.basename(mname),
                        "bytes": blob,
                    })
    except Exception:
        pass

    joined = "\n\n".join(blocks).replace("\r\n", "\n").strip()
    meta = {
        "format": "docx",
        "pages": max(1, len(blocks) // 8 or 1),
        "paragraphs": len(document.paragraphs),
        "tables": table_count,
        "unit": "section",
        "properties": props,
        "ai_builder_signatures": xml_hits,
        "characters": len(joined),
    }
    return joined, [], meta, raw_images


def _reflow_pdf_page_text(raw: str) -> str:
    """Clean hard PDF column line-wraps and end-of-line hyphenation while preserving paragraph breaks."""
    t = raw.replace("\r\n", "\n")
    # Rejoin hyphenated word wraps across lines (e.g. "computa-\ntional" -> "computational")
    t = re.sub(r"([A-Za-zÇĞİÖŞÜçğıöşü])-\n([a-zçğıöşü])", r"\1\2", t)
    # Collapse single intra-paragraph line wraps into spaces while keeping blank-line paragraph breaks
    # and list/heading line starts intact.
    t = re.sub(r"(?<![.\n!?…:])\n(?=[a-zçğıöşü0-9(])", " ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()
def _extract_pdf(data: bytes) -> Tuple[str, List[int], dict, List[dict]]:
    doc = fitz.open(stream=data, filetype="pdf")
    parts: List[str] = []
    page_starts: List[int] = []
    pos = 0
    raw_images: List[dict] = []
    seen_xrefs = set()
    seen_hashes = set()
    meta_dict: Dict[str, str] = {}
    builder_hits: List[dict] = []

    try:
        n_pages = len(doc)
        meta_dict = {k: str(v).strip()[:180] for k, v in (doc.metadata or {}).items() if v}
        xmp = ""
        try:
            xmp = doc.get_xml_metadata() or ""
        except Exception:
            pass
        hay = (" ".join(meta_dict.values()) + " " + xmp).lower()
        seen_b = set()
        for needle, label in AI_BUILDER_SIGNATURES:
            if needle in hay and label not in seen_b:
                seen_b.add(label)
                builder_hits.append({"builder": label, "keyword": needle, "source": "pdf_metadata"})

        for p_idx, page in enumerate(doc, start=1):
            t = _reflow_pdf_page_text(page.get_text("text"))
            if t and pos > 0:
                pos += 2
            page_starts.append(pos)
            if t:
                parts.append(t)
                pos += len(t)

            try:
                for img_entry in page.get_images(full=True):
                    if len(raw_images) >= 12:
                        break
                    xref = img_entry[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    extracted = doc.extract_image(xref)
                    if not extracted or "image" not in extracted:
                        continue
                    blob = extracted["image"]
                    digest = hashlib.sha1(blob).hexdigest()
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)
                    ext = extracted.get("ext", "png")
                    raw_images.append({
                        "location_type": "page",
                        "location": p_idx,
                        "filename": f"page_{p_idx}_img_{xref}.{ext}",
                        "bytes": blob,
                    })
            except Exception:
                pass
    finally:
        doc.close()

    joined = "\n\n".join(parts)
    meta = {
        "format": "pdf",
        "pages": n_pages,
        "unit": "page",
        "properties": meta_dict,
        "ai_builder_signatures": builder_hits,
        "characters": len(joined),
    }
    return joined, page_starts, meta, raw_images


def _decode_plain_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1254", "latin-1"):
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode("utf-8", errors="replace")


def _analyze_embedded_images(
    raw_images: List[dict],
    mode: str,
    progress: Optional[ProgressCb],
    cancelled: Optional[CancelCb],
    deadline: Optional[float] = None,
) -> Tuple[dict, bool]:
    """Filter decorative micro-images, run Image Forensics on up to 3 (fast) or 4 (max), and summarize."""
    valid = []
    for item in raw_images:
        thumb = _make_thumbnail_b64(item["bytes"])
        if thumb is not None:
            valid.append({**item, "thumb_b64": thumb})

    total_found = len(valid)
    limit = config.EMBEDDED_IMAGE_LIMIT[mode]
    # Evenly sample embedded images across the document if more than `limit` (4) exist
    if total_found > limit:
        import numpy as np
        idxs = np.unique(np.round(np.linspace(0, total_found - 1, limit)).astype(int))
        selected = [valid[int(i)] for i in idxs]
    else:
        selected = valid

    items_out: List[dict] = []
    timed_out_partial = False

    try:
        for idx, item in enumerate(selected):
            if cancelled and cancelled():
                raise CancelledError()
            if deadline is not None and time.time() > deadline - 4.0:
                log.warning("Approaching 120s timeout guard before embedded image %d/%d; finalizing early.", idx + 1, len(selected))
                timed_out_partial = True
                break
            log.info("[Embedded Image] Scanning image %d/%d (%s)...", idx + 1, len(selected), item["filename"])
            if progress:
                progress(idx, max(1, len(selected)), "images")
            try:
                # Use single fast Swin pass on embedded figures when on CPU so 4 images finish in ~4-5s
                img_mode = "fast" if not config.HAS_CUDA else mode
                rep = image_forensics.analyze_image(
                    item["bytes"],
                    filename=item["filename"],
                    mode=img_mode,
                    release_after=False,
                )
                items_out.append({
                    "index": idx + 1,
                    "filename": item["filename"],
                    "location_type": item["location_type"],
                    "location": item["location"],
                    "width": rep["image"]["width"],
                    "height": rep["image"]["height"],
                    "ai_probability": rep["ai_signal_score"],
                    "verdict": rep["verdict"],
                    "thumbnail_jpeg_base64": item["thumb_b64"],
                    "spectrum_png_base64": rep["spectrum_png_base64"],
                    "ai_signatures": rep["metadata"]["ai_signatures"],
                })
            except Exception as exc:
                log.warning("Embedded image %s skipped: %r", item["filename"], exc)
    finally:
        manager.release_all()

    ai_flagged = sum(1 for x in items_out if (x["ai_probability"] or 0) >= config.BAND_HYBRID_MAX)
    max_prob = max((x["ai_probability"] or 0.0 for x in items_out), default=None)
    return {
        "total_found": total_found,
        "analyzed_count": len(items_out),
        "truncated": total_found > len(items_out),
        "ai_flagged_count": ai_flagged,
        "max_ai_probability": round(max_prob, 1) if max_prob is not None else None,
        "items": items_out,
    }, timed_out_partial


def analyze_document(
    data: bytes,
    filename: str,
    mode: str = config.DEFAULT_MODE,
    progress: Optional[ProgressCb] = None,
    cancelled: Optional[CancelCb] = None,
) -> dict:
    mode = config.normalize_mode(mode)
    deadline = time.time() + config.ANALYSIS_TIMEOUT_SECONDS
    ext = os.path.splitext((filename or "").lower())[1]
    if ext not in ALLOWED_DOC_EXTS:
        raise ValueError(f"unsupported_file: {ext or 'unknown'}")

    if progress:
        progress(0, 4, "extracting")

    try:
        if ext == ".pdf":
            text, starts, doc_meta, raw_imgs = _extract_pdf(data)
        elif ext == ".pptx":
            text, starts, doc_meta, raw_imgs = _extract_pptx(data)
        elif ext == ".docx":
            text, starts, doc_meta, raw_imgs = _extract_docx(data)
        else:
            raw_txt = _decode_plain_text(data)
            latex_meta = None
            if ext in (".tex", ".latex") or latex_cleaner.is_latex_source(raw_txt, filename=filename):
                text, latex_meta = latex_cleaner.clean_latex_to_prose(raw_txt)
            else:
                text = raw_txt
            starts = []
            doc_meta = {
                "format": "tex" if latex_meta else ext.lstrip("."),
                "pages": 1,
                "unit": "section",
                "properties": {},
                "ai_builder_signatures": [],
                "characters": len(text),
            }
            if latex_meta:
                doc_meta["latex"] = latex_meta
            raw_imgs = []
    except Exception as exc:
        raise ValueError(f"invalid_document: {exc}") from exc

    doc_meta["filename"] = filename

    check_deadline(deadline, cancelled)
    # Analyze text if present, otherwise gracefully handle image-only slides/scanned PDFs
    if text.strip():
        report = text_forensics.analyze_text(
            text,
            mode=mode,
            page_starts=starts or None,
            unit=doc_meta.get("unit", "page"),
            progress=progress,
            cancelled=cancelled,
            deadline=deadline,
            precleaned_latex=doc_meta.get("latex"),
        )
    else:
        report = {
            "mode": mode,
            "mode_label": MODE_NAMES[mode],
            "badge": BADGES[mode],
            "detected_language": "en",
            "low_confidence": True,
            "ai_probability": None,
            "neural_score": None,
            "heuristic_score": None,
            "fusion_weights": {"neural": config.NEURAL_WEIGHT, "heuristic": config.HEURISTIC_WEIGHT},
            "verdict": calibration.standardized_verdict(None, low_confidence=True),
            "score": None,
            "signals": {},
            "chunks": [],
            "sections": [],
            "reasons": [],
            "stats": {
                "total_words": 0,
                "total_tokens": 0,
                "total_chunks": 0,
                "analyzed_chunks": 0,
                "sampled": False,
                "elapsed_seconds": 0.0,
            },
            "warnings": [warning_payload("no_text_layer")],
        }

    # Add AI presentation/document builder metadata findings
    builders = doc_meta.get("ai_builder_signatures", [])
    if builders:
        names = ", ".join(h["builder"] for h in builders)
        report.setdefault("reasons", []).insert(
            0,
            L(
                f"Belge XML/metaverisinde AI sunum/belge oluşturucu izi saptandı: {names}.",
                f"AI presentation/document builder signature detected in XML/metadata: {names}.",
            ),
        )
        # Mildly boost supporting heuristic component if builder metadata is present
        if not report.get("low_confidence") and report.get("neural_score") is not None:
            boosted_h = min(98.0, (report.get("heuristic_score") or 50.0) + 30.0)
            report["heuristic_score"] = round(boosted_h, 1)
            report["ai_probability"] = calibration.fuse_scores(report["neural_score"], boosted_h)
            report["verdict"] = calibration.standardized_verdict(report["ai_probability"], low_confidence=False)

    # Embedded image scanning (.pptx / .pdf / .docx) — capped at 4 images in Max Mode
    embedded_summary, timed_out_partial = _analyze_embedded_images(
        raw_imgs, mode=mode, progress=progress, cancelled=cancelled, deadline=deadline
    )
    if timed_out_partial:
        report.setdefault("warnings", []).append(warning_payload("timeout_partial"))
    if embedded_summary["total_found"] > 0:
        report.setdefault("reasons", []).append(
            L(
                f"Gömülü görsel taraması: {embedded_summary['analyzed_count']}/{embedded_summary['total_found']} "
                f"görsel incelendi ({embedded_summary['ai_flagged_count']} yüksek AI sinyalli).",
                f"Embedded image scan: {embedded_summary['analyzed_count']}/{embedded_summary['total_found']} "
                f"images analyzed ({embedded_summary['ai_flagged_count']} flagged as likely AI).",
            )
        )

    report["document"] = doc_meta
    if ext == ".pdf":
        report["pdf"] = {"filename": filename, "pages": doc_meta["pages"], "characters": doc_meta["characters"]}
    report["embedded_images"] = embedded_summary
    return report
