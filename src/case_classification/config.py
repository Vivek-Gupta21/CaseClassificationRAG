from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
QDRANT_DB_DIR = ROOT_DIR / "qdrant_db"
CHROMA_DB_DIR = ROOT_DIR / "chroma_db"
DATA_DIR = ROOT_DIR / "data"

QDRANT_COLLECTION = "case_classification"
