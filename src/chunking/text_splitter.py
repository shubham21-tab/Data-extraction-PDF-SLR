

import re
from typing import List, Dict, Tuple

from src.ingestion.pdf_reader import ExtractedDocument, TextChunk


PAGE_PATTERN = re.compile(r"--- PAGE (\d+) ---")


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text before chunking.
    """
    # Remove references section (case-insensitive)
    text = re.split(r"\nreferences\n", text, flags=re.I)[0]

    # Remove common journal header/footer patterns (customize if needed)
    text = re.sub(r"IJID.*?\n", "", text, flags=re.I)

    # Remove multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove excessive spaces
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def _split_by_pages(text: str) -> List[Tuple[int, str]]:
    """
    Split full text into (page_number, page_text).
    """
    parts = PAGE_PATTERN.split(text)
    pages = []

    # parts = ["", "1", "text...", "2", "text...", ...]
    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        page_text = parts[i + 1].strip()
        pages.append((page_num, page_text))

    return pages


def split_text_into_chunks(
    full_text: str,
    max_words: int = 400,
    overlap_words: int = 50
) -> List[Dict]:
    """
    Original word-based sliding window chunking (kept for backward compatibility).
    Works on flat text string with page markers.
    """
    # Clean first
    full_text = clean_text(full_text)

    # Step 1: Split by pages
    pages = _split_by_pages(full_text)

    if not pages:
        raise ValueError("No page markers found in text")

    # Step 2: Tag each word with its page
    word_stream = []
    for page_num, page_text in pages:
        words = page_text.split()
        for w in words:
            word_stream.append((w, page_num))

    # Step 3: Sliding window
    chunks = []
    chunk_id = 1
    step = max_words - overlap_words

    for start in range(0, len(word_stream), step):
        end = start + max_words
        window = word_stream[start:end]

        if not window:
            continue

        words = [w for w, _ in window]
        pages_used = sorted(set(p for _, p in window))
        chunk_text = " ".join(words)

        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "pages": pages_used,
            "start_word": start,
            "end_word": end
        })

        chunk_id += 1

    return chunks


def split_chunks_from_document(
    doc: ExtractedDocument,
    max_words: int = 400,
    overlap_words: int = 50
) -> List[Dict]:
    """
    Richer chunking that works directly on ExtractedDocument from PyMuPDF.
    Each chunk carries full metadata: pages, section_heading, element_types.

    Parameters
    ----------
    doc : ExtractedDocument
        Output of extract_document() from pdf_reader.py
    max_words : int
        Max words per chunk
    overlap_words : int
        Overlap between consecutive chunks

    Returns
    -------
    List[Dict]
        List of enriched chunk dicts ready for Qdrant ingestion.
    """
    # Filter out headings-only blocks and empty text
    # Also clean each chunk's text
    text_chunks: List[TextChunk] = [
        c for c in doc.chunks
        if c.text.strip() and c.element_type != "heading"
    ]

    if not text_chunks:
        raise ValueError("No text chunks found in document")

    # Build a word stream tagged with full metadata from each TextChunk
    word_stream: List[Dict] = []

    for tc in text_chunks:
        cleaned = clean_text(tc.text)
        words = cleaned.split()
        for w in words:
            word_stream.append({
                "word": w,
                "page_number": tc.page_number,
                "section_heading": tc.section_heading,
                "element_type": tc.element_type,
                "font_size": tc.font_size,
            })

    # Sliding window over word stream
    chunks = []
    chunk_id = 1
    step = max_words - overlap_words

    for start in range(0, len(word_stream), step):
        end = start + max_words
        window = word_stream[start:end]

        if not window:
            continue

        text = " ".join(w["word"] for w in window)
        pages_used = sorted(set(w["page_number"] for w in window))

        # Use the most common section heading in the window
        headings = [w["section_heading"] for w in window]
        dominant_heading = max(set(headings), key=headings.count)

        # Collect unique element types in window
        element_types = list(set(w["element_type"] for w in window))

        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "pages": pages_used,
            "start_word": start,
            "end_word": end,
            "section_heading": dominant_heading,
            "element_types": element_types,
        })

        chunk_id += 1

    return chunks


def split_by_section(
    doc: ExtractedDocument,
    max_words: int = 300,
    overlap_words: int = 50,
) -> List[Dict]:
    """
    Section-aware chunking — groups TextChunks by section_heading.
    If a section exceeds max_words, falls back to sliding window within that section.
    This preserves medical paper structure (Introduction, Methods, Results etc.)
    and gives much better retrieval than blind sliding window.

    Parameters
    ----------
    doc : ExtractedDocument
        Output of extract_document() from pdf_reader.py
    max_words : int
        Max words per chunk before splitting a section further
    overlap_words : int
        Overlap words when splitting long sections

    Returns
    -------
    List[Dict]
        List of enriched chunk dicts ready for Qdrant ingestion.
    """
    # Filter out headings and empty text, clean each
    text_chunks: List[TextChunk] = [
        c for c in doc.chunks
        if c.text.strip() and c.element_type != "heading"
    ]

    if not text_chunks:
        raise ValueError("No text chunks found in document")

    # Group TextChunks by section_heading
    from collections import defaultdict
    sections: dict = defaultdict(list)
    section_order: List[str] = []

    for tc in text_chunks:
        heading = tc.section_heading or "Unknown"
        if heading not in sections:
            section_order.append(heading)
        sections[heading].append(tc)

    chunks: List[Dict] = []
    chunk_id = 1

    for heading in section_order:
        section_chunks = sections[heading]

        # Build word stream for this section
        word_stream: List[Dict] = []
        for tc in section_chunks:
            cleaned = clean_text(tc.text)
            for w in cleaned.split():
                word_stream.append({
                    "word": w,
                    "page_number": tc.page_number,
                    "element_type": tc.element_type,
                })

        if not word_stream:
            continue

        total_words = len(word_stream)

        if total_words <= max_words:
            # Section fits in one chunk — keep it whole
            text = " ".join(w["word"] for w in word_stream)
            pages_used = sorted(set(w["page_number"] for w in word_stream))
            element_types = list(set(w["element_type"] for w in word_stream))

            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "pages": pages_used,
                "start_word": 0,
                "end_word": total_words,
                "section_heading": heading,
                "element_types": element_types,
            })
            chunk_id += 1

        else:
            # Section too long — sliding window within section
            step = max_words - overlap_words
            for start in range(0, total_words, step):
                end = start + max_words
                window = word_stream[start:end]

                if not window:
                    continue

                text = " ".join(w["word"] for w in window)
                pages_used = sorted(set(w["page_number"] for w in window))
                element_types = list(set(w["element_type"] for w in window))

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": text,
                    "pages": pages_used,
                    "start_word": start,
                    "end_word": end,
                    "section_heading": heading,
                    "element_types": element_types,
                })
                chunk_id += 1

    return chunks

