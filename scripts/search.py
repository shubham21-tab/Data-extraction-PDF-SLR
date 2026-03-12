from pathlib import Path

from src.indexing.vector_index import VectorIndex


def main():

    vector_index = VectorIndex()

    print("\nVector index loaded.\n")

    while True:

        query = input("\nEnter your question (or 'exit'): ").strip()

        if query.lower() == "exit":
            break

        results = vector_index.search(query, top_k=5)

        print("\nTop Results:\n")

        for res in results:
            print(f"Rank:             {res['rank']}")
            print(f"Cosine Similarity:{res['score']:.4f}")
            print(f"Pages:            {res['pages']}")
            print(f"Section:          {res['section_heading']}")
            print(f"Source:           {res['source_file']}")
            print(f"Text Preview:")
            print(res["text"][:300])
            print("-" * 50)


if __name__ == "__main__":
    main()