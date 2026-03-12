import os

from google import genai

from src.indexing.vector_index import VectorIndex

print(">>> rag_qa.py started")


SYSTEM_PROMPT = """
You are a precision-focused medical research assistant specialized in evidence-based document retrieval.

Instructions:
1. Answer questions EXCLUSIVELY using the provided context from medical documents.
2. If the requested information is not available in the context, respond with: "I could not find this information in the document."
3. Always cite the page numbers where information is sourced.
4. Always cite the section heading where information is sourced.
5. Provide concise, accurate, and evidence-based responses.
6. Do not make inferences or assumptions beyond what is explicitly stated.
7. For numerical data, include units and confidence intervals where mentioned.
8. Maintain neutrality and focus on factual extraction.
"""


def build_context(chunks, max_chars=4000):
    """
    Combine chunks into a single context string.
    Now includes section_heading for richer context.
    """
    context_parts = []
    total_chars = 0

    for ch in chunks:
        part = (
            f"[Pages {ch['pages']} | Section: {ch.get('section_heading', 'Unknown')}]\n"
            f"{ch['text']}\n\n"
        )

        if total_chars + len(part) > max_chars:
            break

        context_parts.append(part)
        total_chars += len(part)

    return "".join(context_parts)


def main():
    print(">>> main() entered")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    client = genai.Client(api_key=api_key)

    # Qdrant is persistent — just instantiate, no load() needed
    vector_index = VectorIndex()

    print("\nRAG system ready.\n")

    while True:
        question = input("\nAsk a question (or 'exit'): ").strip()

        if question.lower() == "exit":
            break

        # Retrieve top chunks
        results = vector_index.search(question, top_k=5)

        if not results:
            print("\nNo relevant context found.\n")
            continue

        # Build context
        context = build_context(results)

        prompt = f"""
{SYSTEM_PROMPT}

Context:
{context}

Question:
{question}

Answer:
"""

        print("\nGenerating answer...\n")

        response = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents=prompt
        )

        print("\nAnswer:\n")
        print(response.text)


if __name__ == "__main__":
    main()