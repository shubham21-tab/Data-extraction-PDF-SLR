"""
Qdrant configuration for vector storage.
"""

from pathlib import Path

# ========================
# Database Configuration
# ========================

# Path to local Qdrant storage (persistent disk-based)
QDRANT_PATH = Path("index/vector_store/qdrant_db")

# Collection name for storing vectors
QDRANT_COLLECTION_NAME = "heor_documents"

# Vector dimensions (matching Gemini text-embedding-004 output)
# Gemini embedding-001 produces 768-dimensional vectors
VECTOR_DIMENSIONS = 768

# Similarity metric for vector search
# Options: "Cosine", "Euclidean", "DotProduct"
SIMILARITY_METRIC = "Cosine"

# ========================
# Qdrant Connection Settings (Local)
# ========================

# For local Qdrant instance
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333  # Default Qdrant port (not used for in-memory mode)

# Use in-memory storage for development, or path for persistent storage
# Set to None for in-memory, or provide path for disk-based persistence
USE_MEMORY_STORAGE = False  # Use disk-based storage

# ========================
# Chunk & Metadata Settings
# ========================

# Enable/disable metadata storage in Qdrant
STORE_METADATA = True

# Metadata fields to store with each chunk
METADATA_FIELDS = ["file_name", "page_number", "chunk_id", "source_document"]

# ========================
# Search Settings
# ========================

# Default number of search results to return
DEFAULT_SEARCH_LIMIT = 5

# Similarity threshold for search results (0.0 - 1.0)
# Only return results with similarity score >= threshold
SIMILARITY_THRESHOLD = 0.5
