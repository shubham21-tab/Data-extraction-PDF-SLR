# run from project root as: python scripts/debug_page1.py

import fitz
from pathlib import Path

pdf_files = list(Path("data/raw_pdfs").glob("*.pdf"))
pdf = fitz.open(str(pdf_files[2]))

page = pdf[2]
blocks = page.get_text("dict")["blocks"]

print("=== PAGE 1 BLOCKS ===\n")
for i, block in enumerate(blocks):
    if block["type"] != 0:
        continue
    for line in block["lines"]:
        for span in line["spans"]:
            if span["text"].strip():
                print(f"Block {i} | Font: {span['font']} | Size: {span['size']:.1f} | Text: {span['text'][:80]}")
    print("---")