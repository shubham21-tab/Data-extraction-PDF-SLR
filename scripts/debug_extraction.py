# save as scripts/debug_extraction.py and run it

from src.indexing.vector_index import VectorIndex
from scripts.extract_to_excel import expand_query, build_context
from google import genai
import os

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
vector_index = VectorIndex()

query = expand_query(client)
results = vector_index.search(query, top_k=15)

print("\n=== RETRIEVED CHUNKS ===\n")
for r in results:
    print(f"Rank {r['rank']} | Score: {r['score']} | Pages: {r['pages']} | Section: {r['section_heading']}")
    print(f"Text preview: {r['text'][:200]}")
    print("-" * 60)

context = build_context(results)
print(f"\nTotal context length: {len(context)} chars")