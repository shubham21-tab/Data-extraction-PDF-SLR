import json
from pathlib import Path
from datetime import datetime
from collections import Counter

from src.ingestion.pdf_reader import extract_document
from src.chunking.text_splitter import split_by_section


# Directories (relative to project root)
RAW_PDF_DIR = Path("data/raw_pdfs")
CHUNKS_DIR = Path("data/chunks")


def get_single_pdf(pdf_dir: Path) -> Path:
    """
    Return a PDF found in the given directory.
    Raises an error if no PDF is found.
    """
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")
    return pdf_files[1]


def main():
    # Ensure chunks directory exists
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    # Get PDF directly
    pdf_path = get_single_pdf(RAW_PDF_DIR)
    print(f"\nProcessing PDF: {pdf_path.name}\n")

    # Extract structured document with full metadata
    doc = extract_document(pdf_path)
    print(f"Pages extracted: {max(c.page_number for c in doc.chunks)}")
    print(f"Total elements extracted: {len(doc.chunks)}")

    # Section-aware chunking — groups text by section heading
    # Falls back to sliding window if a section is too long
    chunks = split_by_section(
        doc,
        max_words=300,      # smaller = more precise retrieval
        overlap_words=50,
    )

    # Add source metadata to each chunk
    enriched_chunks = []
    for chunk in chunks:
        chunk_record = {
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "pages": chunk["pages"],
            "start_word": chunk.get("start_word", 0),
            "end_word": chunk.get("end_word", 0),
            "section_heading": chunk["section_heading"],
            "element_types": chunk.get("element_types", []),
            "source_file": pdf_path.name,
            "doc_title": doc.metadata.get("title", ""),
            "doc_author": doc.metadata.get("author", ""),
            "created_at": datetime.utcnow().isoformat()
        }
        enriched_chunks.append(chunk_record)

    # Save to JSON
    output_file = CHUNKS_DIR / f"{pdf_path.stem}_chunks.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(enriched_chunks, f, indent=2, ensure_ascii=False)

    print(f"Total chunks created: {len(enriched_chunks)}")
    print(f"Chunks saved to: {output_file}\n")

    # Print section breakdown for inspection
    sections = Counter(c["section_heading"] for c in enriched_chunks)
    print("Chunks per section:")
    for section, count in sections.most_common():
        print(f"  {section}: {count} chunk(s)")


if __name__ == "__main__":
    main()

