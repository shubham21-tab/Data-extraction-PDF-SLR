import os
import json
from pathlib import Path
from typing import List, Dict

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)
from google import genai


QDRANT_STORAGE_PATH = "qdrant_storage"  # local folder, no Docker needed


class VectorIndex:
    """
    Vector index using Gemini embeddings + Qdrant as vector store.
    Replaces the previous FAISS-based implementation.
    """

    def __init__(
        self,
        collection_name: str = "medical_papers",
        model_name: str = "models/gemini-embedding-001",
    ):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set")

        self.client = genai.Client(api_key=api_key)
        self.model = model_name
        self.collection_name = collection_name

        # Local file-based Qdrant — no Docker or Cloud needed
        self.qdrant = QdrantClient(path=QDRANT_STORAGE_PATH)

    def load_chunks(self, chunks_path: Path) -> List[Dict]:
        """
        Load chunk JSON file.
        """
        if not chunks_path.exists():
            raise FileNotFoundError(chunks_path)

        with open(chunks_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings using Gemini API.
        Returns list of embedding vectors.
        """
        print("Generating embeddings (Gemini API)...")
        vectors = []

        for i, text in enumerate(texts, start=1):
            print(f"Embedding chunk {i}/{len(texts)}")
            response = self.client.models.embed_content(
                model=self.model,
                contents=text,
            )
            vectors.append(response.embeddings[0].values)

        return vectors

    def _embed_query(self, query: str) -> List[float]:
        """
        Embed a single query string.
        """
        response = self.client.models.embed_content(
            model=self.model,
            contents=query,
        )
        return response.embeddings[0].values

    def _ensure_collection(self, dimension: int) -> None:
        """
        Create Qdrant collection if it doesn't exist.
        Uses cosine similarity to match previous FAISS normalized IP behaviour.
        """
        existing = [c.name for c in self.qdrant.get_collections().collections]

        if self.collection_name not in existing:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=dimension,
                    distance=Distance.COSINE,
                ),
            )
            print(f"Collection '{self.collection_name}' created")
        else:
            print(f"Collection '{self.collection_name}' already exists")

    def build_index(self, chunks: List[Dict]) -> None:
        """
        Embed chunks and upsert into Qdrant collection.
        Each chunk's metadata is stored as Qdrant payload.
        """
        texts = [c["text"] for c in chunks]
        vectors = self._embed_texts(texts)

        dimension = len(vectors[0])
        print(f"Embedding dimension: {dimension}")

        self._ensure_collection(dimension)

        # Build Qdrant points — chunk_id as point ID, full chunk as payload
        points = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=chunk["chunk_id"],
                    vector=vector,
                    payload={
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        "pages": chunk["pages"],
                        "start_word": chunk["start_word"],
                        "end_word": chunk["end_word"],
                        "section_heading": chunk.get("section_heading", ""),
                        "element_types": chunk.get("element_types", []),
                        "source_file": chunk.get("source_file", ""),
                        "doc_title": chunk.get("doc_title", ""),
                        "doc_author": chunk.get("doc_author", ""),
                        "created_at": chunk.get("created_at", ""),
                    },
                )
            )

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i: i + batch_size]
            self.qdrant.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            print(f"Upserted {min(i + batch_size, len(points))}/{len(points)} points")

        print(f"Index built with {len(points)} vectors in '{self.collection_name}'")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Search similar chunks using cosine similarity in Qdrant.
        Returns results with same structure as before for compatibility.
        """
        print("Embedding query...")
        query_vector = self._embed_query(query)

        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        output = []
        for rank, hit in enumerate(response.points, start=1):
            payload = hit.payload
            output.append({
                "rank": rank,
                "score": round(hit.score, 4),
                "chunk_id": payload.get("chunk_id"),
                "text": payload.get("text"),
                "pages": payload.get("pages"),
                "source_file": payload.get("source_file"),
                "section_heading": payload.get("section_heading", ""),
                "doc_title": payload.get("doc_title", ""),
                "doc_author": payload.get("doc_author", ""),
            })

        return output

    def delete_collection(self) -> None:
        """
        Delete the Qdrant collection. Useful for reindexing from scratch.
        """
        self.qdrant.delete_collection(self.collection_name)
        print(f"Collection '{self.collection_name}' deleted")