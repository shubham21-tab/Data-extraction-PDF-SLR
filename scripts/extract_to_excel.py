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

VECTOR_STORE_DIR = Path("index/vector_store")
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
# LLM Prompt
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

def build_context(chunks, max_chars=6500):

    parts = []
    total = 0

    for ch in chunks:

        part = f"[Pages {ch['pages']}]\n{ch['text']}\n\n"

        if total + len(part) > max_chars:
            break

        parts.append(part)
        total += len(part)

    return "".join(parts)


def extract_fields(client, context):

    fields_list = "\n".join([f'- "{field}": {FIELDS[field]}' for field in FIELDS])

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

    # -------- Clean common wrappers --------

    # Remove markdown ```json ``` wrappers
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "").strip()

    # Try to isolate JSON object
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1:
        text = text[start:end + 1]

    # -------- Parse JSON --------

    try:
        data = json.loads(text)
    except Exception:
        print("\n----- RAW LLM OUTPUT -----\n")
        print(response.text)
        print("\n--------------------------\n")

        raise ValueError("LLM did not return valid JSON")

    return data

print("enetring main")
# ------------------------
# Main
# ------------------------

def main():
    print("entered main")

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    client = genai.Client(api_key=api_key)

    # Load vector index (current PDF only)
    vector_index = VectorIndex()

    index_path = VECTOR_STORE_DIR / "faiss.index"
    metadata_path = VECTOR_STORE_DIR / "metadata.json"

    vector_index.load(index_path, metadata_path)

    print("Index loaded")

    # Query for extraction
    query = """
economic evaluation model cost effectiveness
intervention comparator perspective outcome discount rate
"""

    # Retrieve relevant chunks
    results = vector_index.search(query, top_k=12)

    if not results:
        raise ValueError("No context retrieved")

    context = build_context(results)

    print("Context prepared")

    # Extract fields
    print("Extracting fields...")

    data = extract_fields(client, context)

    # Normalize row
    row = {}

    for field in FIELDS:
        row[field] = data.get(field, "NA")

    # Get PDF name from metadata
    if results and "source_file" in results[0]:
        row["PDF"] = results[0]["source_file"].replace(".txt", ".pdf")
    else:
        row["PDF"] = "Unknown"

    # Ensure output dir exists
    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    # Append to existing Excel (always)
    if OUTPUT_FILE.exists():

        df_old = pd.read_excel(OUTPUT_FILE)

        df_new = pd.DataFrame([row])

        df = pd.concat([df_old, df_new], ignore_index=True)

    else:
        df = pd.DataFrame([row])

    df.to_excel(OUTPUT_FILE, index=False)

    print("\nExtraction appended to Excel")
    print("Saved to:", OUTPUT_FILE.resolve())
if __name__ == "__main__":
    main()