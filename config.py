import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
EXTRACTED_IMAGES_DIR = PROJECT_ROOT / "extracted_images"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(exist_ok=True)
EXTRACTED_IMAGES_DIR.mkdir(exist_ok=True)

# ColPali models
COLPALI_MODEL_CUDA = "vidore/colpali-v1.3"
COLPALI_MODEL_CPU = "vidore/colSmol-256M"

# Qdrant
QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION = "multimodal-docs"
QDRANT_VECTOR_NAME = "colpali"

# Text chunking (Path A)
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# Retrieval
TOP_K = 3

# LLM (Gemini via Vertex AI)
GOOGLE_CREDENTIALS_JSON = PROJECT_ROOT / "apis-for-interns-770d1d7a9d70.json"
GOOGLE_PROJECT = "apis-for-interns"
GOOGLE_LOCATION = "us-central1"
GEMINI_MODEL = "gemini-2.5-flash"
LLM_TEMPERATURE = 0.1
