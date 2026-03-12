import os
import json
from pathlib import Path

import pandas as pd
from google import genai

from src.indexing.vector_index import VectorIndex

print("process started")

# ------------------------
# Paths
# ------------------------

OUTPUT_FILE = Path("output/heor_extraction.xlsx")


# ------------------------
# Excel Columns (Schema)
# ------------------------

FIELDS = {
    # Study Identification & Classification
    "Study name": "The official name or identifier given to the study by its authors.",
    "Title": "Full title of the research paper or report.",
    "Literature classification (Journal Articles, HTA)": "Type of publication (e.g., Peer-reviewed journal, Health Technology Assessment report, White paper).",
    "Publication year": "Year the study was published (format: YYYY).",
    "Country": "Country or countries where the study was conducted or whose health system is analyzed.",

    # Study Content & Methodology
    "Objective": "Primary goal and research question(s) addressed by the study.",
    "Intervention Type": "Category of intervention (e.g., Pharmaceutical, Medical Device, Surgical Procedure, Preventive Program).",
    "Intervention": "Detailed description of the health technology or intervention being evaluated.",
    "Comparators": "Benchmark comparisons (standard treatment, usual care, placebo, or alternative interventions).",

    # Model Specification
    "Perspective of the model": "Decision-maker perspective (e.g., Health System, Societal, Payer, Patient).",
    "Economic analysis type": "Type of analysis conducted (e.g., Cost-Effectiveness Analysis, Cost-Utility Analysis, Budget Impact Analysis).",
    "Model structure": "Framework design (e.g., Decision tree, Markov model, Microsimulation, Hybrid model).",
    "Health states used in model structure": "Distinct health conditions modeled in the analysis.",

    # Temporal & Economic Parameters
    "Time horizon": "Length of time over which costs and outcomes are projected (e.g., 5 years, lifetime).",
    "Cycle length": "Time interval between model cycles (e.g., annual, quarterly, monthly). Important for Markov models.",
    "Discount rate (%) Benefits": "Annual discount rate applied to health outcomes (QALYs, LYs). Typical range: 0-5%.",
    "Discount rate (%) Cost": "Annual discount rate applied to monetary costs. Typical range: 0-5%.",

    # Results & Analysis Quality
    "Result - cost-effective? (Yes / No)": "Conclusion on cost-effectiveness based on ICER threshold or WTP.",
    "Is uncertainty analysis conducted? If yes, then what type?": "Sensitivity and probabilistic analysis methods used (e.g., One-way SA, PSA, Tornado diagram).",

    # Metadata
    "PDF": "Source document filename for traceability.",
    "Location": "Geographic context or specific region/setting where findings apply.",
    "Model critiques": "Identified limitations, methodological weaknesses, or quality concerns in the study design.",
}


# ------------------------
# System Prompt
# ------------------------

SYSTEM_PROMPT = """
You are a precision Health Economics and Outcomes Research (HEOR) specialist responsible for extracting structured data from medical and health economic evaluation papers.

Core Principles:
1. Extract ONLY information explicitly stated in the provided context.
2. Never infer, estimate, or make assumptions.
3. Return valid, well-formed JSON with exact key names.
4. Use "NA" only for fields where information is genuinely absent.
5. Preserve exact values, units, and formatting from source documents.

Data Extraction Standards:
- Numerical values: Include original units and precision.
- Dates: Use ISO 8601 format (YYYY-MM-DD) unless source specifies otherwise.
- Currency: Include currency symbol and year if applicable.
- Ranges: Capture both lower and upper bounds.
- Missing data: Mark as "NA" with brief explanation if critical.

Output Validation:
- Ensure JSON is syntactically valid.
- Verify all required fields are present.
- Validate field names match specification exactly.
"""


# ------------------------
# Helpers
# ------------------------

def build_context(chunks: list, max_chars: int = 10000) -> str:
    """
    Combine chunks into context string.
    Includes section heading, deduplicates by chunk_id.
    Sorted by page number so context flows naturally.
    """
    seen_ids = set()
    unique_chunks = []

    for ch in chunks:
        cid = ch.get("chunk_id")
        if cid not in seen_ids:
            seen_ids.add(cid)
            unique_chunks.append(ch)

    # Sort by first page number so context reads in document order
    unique_chunks.sort(key=lambda c: c["pages"][0] if c["pages"] else 0)

    parts = []
    total = 0

    for ch in unique_chunks:
        part = (
            f"[Pages {ch['pages']} | Section: {ch.get('section_heading', 'Unknown')}]\n"
            f"{ch['text']}\n\n"
        )
        if total + len(part) > max_chars:
            break
        parts.append(part)
        total += len(part)

    return "".join(parts)


def expand_query(client) -> str:
    """
    Use Gemini to expand the extraction query for better retrieval.
    Generates a rich query covering all HEOR field topics.
    """
    response = client.models.generate_content(
        model="models/gemini-2.5-flash",
        contents=(
            "Generate a single dense search query (max 60 words) that would retrieve "
            "the most relevant chunks from a health economic evaluation paper. "
            "The query should cover: study title, objective, intervention, comparator, "
            "economic model type, model structure, health states, time horizon, cycle length, "
            "discount rate, perspective, cost-effectiveness results, ICER, sensitivity analysis, "
            "limitations. Return ONLY the query text, nothing else."
        )
    )
    expanded = response.text.strip()
    print(f"Expanded query: {expanded[:100]}...")
    return expanded


def extract_fields(client, context: str) -> dict:
    """
    Call Gemini to extract all HEOR fields from context.
    """
    fields_list = "\n".join(
        [f'- "{field}": {FIELDS[field]}' for field in FIELDS]
    )

    prompt = f"""
{SYSTEM_PROMPT}

IMPORTANT:
Return ONLY valid JSON.
Do NOT include explanations.
Do NOT include markdown.
Do NOT include code blocks.

Context:
{context}

Extract the following fields:

{fields_list}

Return a JSON object with exactly these keys.
"""

    response = client.models.generate_content(
        model="models/gemini-2.5-flash",
        contents=prompt
    )

    text = response.text.strip()

    # Clean markdown wrappers if present
    if text.startswith("```"):
        text = text.strip("`").replace("json", "").strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]

    try:
        data = json.loads(text)
    except Exception:
        print("\n----- RAW LLM OUTPUT -----\n")
        print(response.text)
        print("\n--------------------------\n")
        raise ValueError("LLM did not return valid JSON")

    return data


def save_to_excel(row: dict) -> None:
    """
    Save row to Excel with deduplication by PDF name.
    - If PDF already exists in file → replace that row
    - If not → append new row
    """
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    pdf_name = row.get("PDF", "Unknown")

    if OUTPUT_FILE.exists():
        df = pd.read_excel(OUTPUT_FILE)

        if "PDF" in df.columns and pdf_name in df["PDF"].values:
            # Drop existing row for this PDF, then append fresh row
            df = df[df["PDF"] != pdf_name].reset_index(drop=True)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            print(f"Updated existing row for: {pdf_name}")
        else:
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            print(f"Appended new row for: {pdf_name}")
    else:
        df = pd.DataFrame([row])
        print(f"Created new Excel file for: {pdf_name}")

    df.to_excel(OUTPUT_FILE, index=False)


# ------------------------
# Main
# ------------------------

print("entering main")


def main():
    print("entered main")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    client = genai.Client(api_key=api_key)

    # Qdrant is persistent — no load() needed
    vector_index = VectorIndex()
    print("Index ready")

    # Step 1: Always fetch header chunk first (title, authors, year, journal)
    # This guarantees title/publication info is always in context
    header_results = vector_index.search(
        "study title authors publication year journal country",
        top_k=3
    )

    # Step 2: Expand query for HEOR content
    query = expand_query(client)
    content_results = vector_index.search(query, top_k=12)

    # Step 3: Merge — header chunks first, then content chunks
    seen_ids = set()
    all_results = []
    for r in header_results + content_results:
        cid = r.get("chunk_id")
        if cid not in seen_ids:
            seen_ids.add(cid)
            all_results.append(r)

    if not all_results:
        raise ValueError("No context retrieved")

    print(f"Retrieved {len(all_results)} unique chunks")

    # Step 4: Build context — header chunks always first
    header_chunks = [r for r in all_results if r.get("section_heading") == "Document Header"]
    other_chunks = [r for r in all_results if r.get("section_heading") != "Document Header"]
    other_chunks.sort(key=lambda c: c["pages"][0] if c["pages"] else 0)
    ordered = header_chunks + other_chunks

    context = build_context(ordered, max_chars=10000)
    print(f"Context length: {len(context)} chars")

    # Step 5: Extract fields
    print("Extracting fields...")
    data = extract_fields(client, context)

    # Step 6: Normalize row
    row = {field: data.get(field, "NA") for field in FIELDS}

    # Set PDF name from retrieved chunks
    row["PDF"] = all_results[0].get("source_file", "Unknown") if all_results else "Unknown"

    # Step 7: Save with deduplication
    save_to_excel(row)

    print("\nExtraction complete")
    print("Saved to:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()