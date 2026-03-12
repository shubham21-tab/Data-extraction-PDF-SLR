from pathlib import Path

print(">>> build_index.py started")

from src.indexing.vector_index import VectorIndex


CHUNKS_DIR = Path("data/chunks")


def main():
    print(">>> main() entered")

    chunk_files = list(CHUNKS_DIR.glob("*_chunks.json"))

    if not chunk_files:
        raise FileNotFoundError("No chunk files found in data/chunks")

    chunks_path = chunk_files[1]

    print(f"Using: {chunks_path.name}")

    vector_index = VectorIndex()

    chunks = vector_index.load_chunks(chunks_path)

    print(f"Loaded {len(chunks)} chunks")

    vector_index.build_index(chunks)

    print("Done! Data persisted in qdrant_storage/")


if __name__ == "__main__":
    main()