import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
UPLOADS_DIR = BASE_DIR / "uploads"

# Things here i can adjust depending on what size I want
# Chunking defaults
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval defaults
TOP_K = 5
SIMILARITY_THRESHOLD = 0.3

# Models
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini-2.5-flash"

# My API key — set in .env
API_KEY_FOR_MODEL = os.getenv("API_KEY_FOR_MODEL", "")

# Conversation memory window

MEMORY_SIZE = 5
