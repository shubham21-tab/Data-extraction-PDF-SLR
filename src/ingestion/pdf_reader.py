import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Set
from collections import Counter

import fitz  # pymupdf


# Known medical paper section headings (case-insensitive)
KNOWN_SECTIONS: Set[str] = {
    "abstract", "introduction", "background", "methods", "methodology",
    "materials and methods", "study design", "results", "findings",
    "discussion", "conclusion", "conclusions", "limitations",
    "sensitivity analysis", "cost-effectiveness", "economic model",
    "model structure", "health states", "parameters", "data sources",
    "outcomes", "interventions", "comparators", "perspective",
    "time horizon", "discount rate", "uncertainty analysis",
    "probabilistic sensitivity analysis", "acknowledgements",
    "funding", "supplementary", "appendix",
}

# Numbered section pattern: "1. Introduction", "2.3. Model Structure" etc.
NUMBERED_SECTION_RE = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][a-zA-Z\s\-]{2,60}$")


@dataclass
class TextChunk:
    text: str
    page_number: int
    element_type: str      # "heading", "paragraph", "list"
    section_heading: str
    element_index: int
    font_size: float
    bbox: tuple


@dataclass
class ExtractedDocument:
    chunks: List[TextChunk] = field(default_factory=list)
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)


def _detect_body_font_size(pdf: fitz.Document) -> float:
    """Most common font size = body text."""
    font_size_counts: Counter = Counter()
    for page in pdf:
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if span["text"].strip():
                        font_size_counts[round(span["size"], 1)] += 1
    return font_size_counts.most_common(1)[0][0] if font_size_counts else 10.0


def _find_title_page(pdf: fitz.Document) -> int:
    """
    Find the actual title page automatically.
    Searches first 5 pages for the one with the largest font size —
    that's always the title page in academic papers regardless of PDF structure.
    """
    best_page = 0
    best_max_size = 0.0

    for page_num in range(min(5, len(pdf))):
        page = pdf[page_num]
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    if span["text"].strip() and span["size"] > best_max_size:
                        best_max_size = span["size"]
                        best_page = page_num

    print(f"Title page detected: page {best_page + 1} (max font size: {best_max_size:.1f}pt)")
    return best_page


def _extract_title_block(pdf: fitz.Document, title_page: int) -> str:
    """
    Extract title, authors, journal, year from the title page as a
    dedicated context string. Works for any PDF layout.
    Collects all text blocks sorted by font size — largest = title.
    """
    page = pdf[title_page]
    blocks_data = []

    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        parts = []
        max_size = 0.0
        for line in block["lines"]:
            for span in line["spans"]:
                t = span["text"].strip()
                if t:
                    parts.append(t)
                    max_size = max(max_size, span["size"])
        text = " ".join(parts).strip()
        if text and len(text) > 4:
            blocks_data.append((max_size, text))

    # Sort by font size descending — title first, then authors, journal etc.
    blocks_data.sort(key=lambda x: x[0], reverse=True)

    # Take meaningful blocks (skip pure numbers, very short strings)
    title_lines = []
    for _, text in blocks_data[:8]:
        if not text.strip().isdigit() and len(text.strip()) > 5:
            title_lines.append(text.strip())

    return "\n".join(title_lines)


def _is_section_heading(
    text: str,
    font_name: str,
    font_size: float,
    body_font_size: float,
) -> bool:
    """
    Detect section headings using multiple strategies:
    1. Known section name
    2. Numbered heading pattern (e.g. "2.3. Model Structure")
    3. Italic + numbered (common in medical journals like Viruses, MDPI)
    4. Font size / bold based
    """
    t = text.strip()

    # Known section names
    if t.lower() in KNOWN_SECTIONS:
        return True

    # Numbered section headings
    if NUMBERED_SECTION_RE.match(t):
        return True

    is_bold = any(kw in font_name.lower() for kw in ["bold", "black", "-bd", ",b"])
    is_italic = "ital" in font_name.lower()
    is_larger = font_size >= body_font_size + 1.0
    is_short = len(t.split()) <= 10

    # Italic short text at body size = subsection heading (common in MDPI journals)
    if is_italic and is_short and font_size >= body_font_size - 0.5:
        return True

    # Larger or bold + short
    if (is_larger or is_bold) and is_short:
        return True

    return False


def _is_noise(text: str, page_number: int, title_page: int) -> bool:
    """
    Filter noise. Title page is fully preserved.
    Other pages filtered for DOIs, URLs, reference entries etc.
    """
    t = text.strip()

    if t.isdigit():
        return True
    if len(t) < 4:
        return True
    if re.match(r"^\d+\.\s", t) or re.match(r"^\[\d+\]", t):
        return True

    # Title page — only filter hard noise
    if page_number == title_page + 1:  # +1 because page_number is 1-indexed
        hard_noise = ["©", "copyright", "all rights reserved", "downloaded from"]
        return any(p in t.lower() for p in hard_noise)

    # All other pages — full filter
    noise_patterns = [
        "doi:", "http", "www.", "©", "copyright",
        "all rights reserved", "downloaded from",
        "published by", "received:", "accepted:",
        "correspondence:", "email:", "tel:", "fax:",
        "crossref", "pubmed", "available online",
        "accessed on",
    ]
    return any(p in t.lower() for p in noise_patterns)


def _is_reference_section(text: str) -> bool:
    return text.strip().lower() in {"references", "bibliography", "works cited"}


def extract_text_with_page_markers(pdf_path: Path) -> str:
    doc = extract_document(pdf_path)
    return doc.raw_text


def extract_document(pdf_path: Path) -> ExtractedDocument:
    """
    Robust extraction that works for any academic PDF layout:
    - Auto-detects title page (no hardcoded page index)
    - Detects numbered italic section headings (MDPI/Viruses journal style)
    - Filters reference sections and noise
    - Injects title block as first chunk for reliable metadata extraction
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf = fitz.open(str(pdf_path))
    metadata = pdf.metadata
    body_font_size = _detect_body_font_size(pdf)
    print(f"Detected body font size: {body_font_size}pt")

    # Auto-detect title page
    title_page = _find_title_page(pdf)
    title_block_text = _extract_title_block(pdf, title_page)
    print(f"Title block extracted: {title_block_text[:100]}...")

    chunks: List[TextChunk] = []
    raw_pages: dict = {}
    current_heading = "Document Header"
    element_index = 0
    in_references = False

    # Inject title block as the very first chunk
    # Tagged as "Document Header" so it's always retrieved for metadata fields
    chunks.append(TextChunk(
        text=title_block_text,
        page_number=title_page + 1,
        element_type="paragraph",
        section_heading="Document Header",
        element_index=element_index,
        font_size=body_font_size,
        bbox=(0, 0, 0, 0),
    ))
    raw_pages.setdefault(title_page + 1, []).append(title_block_text)
    element_index += 1

    for page_num in range(len(pdf)):
        page = pdf[page_num]
        page_number = page_num + 1
        blocks = page.get_text("dict")["blocks"]

        for block in blocks:
            if block["type"] != 0:
                continue

            block_text_parts = []
            font_sizes = []
            font_names = []

            for line in block["lines"]:
                for span in line["spans"]:
                    span_text = span["text"].strip()
                    if span_text:
                        block_text_parts.append(span_text)
                        font_sizes.append(span["size"])
                        font_names.append(span["font"])

            text = " ".join(block_text_parts).strip()

            if not text:
                continue

            # Stop at references
            if _is_reference_section(text):
                in_references = True
                continue

            if in_references:
                continue

            # Filter noise
            if _is_noise(text, page_number, title_page):
                continue

            avg_font_size = sum(font_sizes) / len(font_sizes)
            dominant_font = max(set(font_names), key=font_names.count)

            is_heading = _is_section_heading(
                text, dominant_font, avg_font_size, body_font_size
            )
            element_type = "heading" if is_heading else (
                "list" if text.strip().startswith(("-", "•", "*", "·")) else "paragraph"
            )

            # Update section heading — use known sections or numbered headings
            if element_type == "heading":
                t_lower = text.strip().lower()
                if t_lower in KNOWN_SECTIONS or NUMBERED_SECTION_RE.match(text.strip()):
                    current_heading = text.strip()

            chunks.append(TextChunk(
                text=text,
                page_number=page_number,
                element_type=element_type,
                section_heading=current_heading,
                element_index=element_index,
                font_size=round(avg_font_size, 2),
                bbox=block["bbox"],
            ))

            raw_pages.setdefault(page_number, []).append(text)
            element_index += 1

    pdf.close()

    raw_parts: List[str] = []
    for page_num in sorted(raw_pages.keys()):
        raw_parts.append(f"\n\n--- PAGE {page_num} ---\n\n")
        raw_parts.append("\n".join(raw_pages[page_num]))
    raw_text = "".join(raw_parts)

    return ExtractedDocument(chunks=chunks, raw_text=raw_text, metadata=metadata)