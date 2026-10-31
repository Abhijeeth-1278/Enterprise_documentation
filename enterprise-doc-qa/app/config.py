"""
Configuration module for the Enterprise Documentation Q&A Assistant.
Loads settings from environment variables and .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env file from project root
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    # --- API Keys ---
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # --- Vector DB Persistence ---
    _raw_dir: str = os.getenv("CHROMA_PERSIST_DIR", "")
    CHROMA_PERSIST_DIR: str = str((PROJECT_ROOT / (_raw_dir.lstrip("./\\") if _raw_dir else "chroma_db")).resolve())
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "enterprise_docs")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # --- Retrieval ---
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))

    # --- Models ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
    GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "gemini-2.0-flash")


settings = Settings()
