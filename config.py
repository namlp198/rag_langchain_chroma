from pathlib import Path

# ===== Path =====
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# ===== Embedding =====
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ===== Local LLM via Ollama =====
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL_NAME = "llama3"

# ===== Chunking =====
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80

# ===== Retrieval =====
TOP_K = 3

# ===== Debug =====
SHOW_RETRIEVED_TEXT = True