"""
Vector store module for the Enterprise Documentation Q&A Assistant.
Handles document embedding, storage, and similarity search.
Uses Google Gemini text-embedding-004 when GEMINI_API_KEY is available,
and includes a high-performance local cosine vector engine for zero-dependency portability.
"""

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from app.config import settings
from app.ingestion import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding Providers
# ---------------------------------------------------------------------------

class GeminiEmbeddingFunction:
    """Embedding function backed by Google Gemini text-embedding-004."""

    def __init__(self, api_key: str, model: str = settings.EMBEDDING_MODEL):
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using Gemini API."""
        if not texts:
            return []

        batch_size = 64
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                )
                for emb in response.embeddings:
                    all_embeddings.append(list(emb.values))
            except Exception as e:
                logger.error("Gemini embedding batch failed: %s", e)
                raise

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        res = self.embed_documents([text])
        return res[0] if res else []


class LocalSemanticEmbeddingFunction:
    """
    Deterministic semantic hash embedding with TF-IDF n-gram feature mapping.
    Produces 768-dimensional normalized dense vectors.
    Ensures 100% offline usability without external API dependencies.
    """

    DIM = 768
    STOPWORDS = {
        "what", "is", "the", "are", "for", "how", "much", "does", "do", "can", "could",
        "would", "should", "i", "you", "we", "they", "me", "my", "your", "our", "a", "an",
        "of", "to", "in", "with", "at", "by", "from", "on", "it", "this", "that", "these",
        "those", "and", "or", "be", "as", "about", "please", "tell", "explain", "describe",
        "find", "show", "give", "help", "need", "want", "know", "see", "get", "using", "use",
        "any", "some", "which", "where", "when", "why", "who", "there", "here", "also", "just"
    }

    def _text_to_vector(self, text: str) -> list[float]:
        tokens = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in self.STOPWORDS]
        vec = np.zeros(self.DIM, dtype=np.float32)

        if not tokens:
            return vec.tolist()

        # Generate unigrams and bigrams
        terms = list(tokens)
        for i in range(len(tokens) - 1):
            terms.append(f"{tokens[i]}_{tokens[i+1]}")

        for term in terms:
            # Deterministic hash to dimension
            h = int(hashlib.sha256(term.encode("utf-8")).hexdigest(), 16)
            idx = h % self.DIM
            sign = 1.0 if ((h >> 16) & 1) else -1.0
            vec[idx] += sign

        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._text_to_vector(text)


# ---------------------------------------------------------------------------
# Vector Store Manager
# ---------------------------------------------------------------------------

class VectorStoreManager:
    """
    Persistent Vector Store Manager.
    Provides cosine-distance similarity search, metadata filtering,
    collection persistence, and inspection statistics.
    """

    def __init__(
        self,
        persist_dir: str = settings.CHROMA_PERSIST_DIR,
        collection_name: str = settings.COLLECTION_NAME,
        api_key: str | None = None,
    ):
        self._persist_dir = Path(persist_dir)
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._collection_name = collection_name
        self._store_file = self._persist_dir / f"{collection_name}.json"

        self._api_key = api_key or settings.GEMINI_API_KEY
        self.is_gemini_active = bool(self._api_key and not self._api_key.startswith("your-") and len(self._api_key) > 10)

        if self.is_gemini_active:
            try:
                self._embedder = GeminiEmbeddingFunction(api_key=self._api_key)
                logger.info("Using Gemini text-embedding-004 provider.")
            except Exception as e:
                logger.warning("Could not initialize Gemini embedder (%s). Falling back to local semantic embedder.", e)
                self._embedder = LocalSemanticEmbeddingFunction()
                self.is_gemini_active = False
        else:
            logger.info("No Gemini API key provided. Using local semantic embedding engine.")
            self._embedder = LocalSemanticEmbeddingFunction()

        # In-memory document index
        self._documents: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        """Load stored vectors from disk if available."""
        if self._store_file.exists():
            try:
                data = json.loads(self._store_file.read_text(encoding="utf-8"))
                self._documents = data.get("documents", [])
                logger.info("Loaded %d documents from %s", len(self._documents), self._store_file)
            except Exception as e:
                logger.warning("Failed to load vector store from disk: %s", e)
                self._documents = []
        else:
            self._documents = []

    def _save(self) -> None:
        """Persist vectors and metadata to disk."""
        try:
            self._store_file.write_text(
                json.dumps({"documents": self._documents}, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.error("Failed to save vector store to disk: %s", e)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(self, docs: list[Document]) -> int:
        """
        Embed and store a list of Document objects.
        Returns the number of documents added.
        """
        if not docs:
            return 0

        texts = [doc.text for doc in docs]
        logger.info("Computing embeddings for %d passages...", len(texts))
        embeddings = self._embedder.embed_documents(texts)

        start_id = len(self._documents)
        for i, (doc, emb) in enumerate(zip(docs, embeddings)):
            entry = {
                "id": f"doc_{start_id + i}",
                "text": doc.text,
                "embedding": emb,
                "metadata": {
                    k: (str(v) if v is not None else "")
                    for k, v in doc.metadata.items()
                },
            }
            self._documents.append(entry)

        self._save()
        logger.info("Added %d passages. Total index size: %d", len(docs), len(self._documents))
        return len(docs)

    def search(self, query: str, top_k: int = settings.TOP_K) -> dict[str, Any]:
        """
        Search for passages most relevant to query using cosine distance.
        Cosine distance = 1 - cosine_similarity (0.0 = identical, 2.0 = opposite).
        """
        if not self._documents:
            return {"ids": [], "documents": [], "metadatas": [], "distances": []}

        query_vec = np.array(self._embedder.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm == 0:
            q_norm = 1.0

        scores: list[tuple[float, dict[str, Any]]] = []

        for item in self._documents:
            doc_vec = np.array(item["embedding"], dtype=np.float32)
            d_norm = np.linalg.norm(doc_vec)
            if d_norm == 0:
                d_norm = 1.0

            # Cosine similarity
            similarity = float(np.dot(query_vec, doc_vec) / (q_norm * d_norm))
            # Bound between -1 and 1
            similarity = max(-1.0, min(1.0, similarity))
            # Cosine distance
            distance = float(1.0 - similarity)
            scores.append((distance, item))

        # Sort by lowest distance first
        scores.sort(key=lambda x: x[0])
        top_results = scores[:top_k]

        return {
            "ids": [item["id"] for _, item in top_results],
            "documents": [item["text"] for _, item in top_results],
            "metadatas": [item["metadata"] for _, item in top_results],
            "distances": [dist for dist, _ in top_results],
        }

    def get_collection_stats(self) -> dict[str, Any]:
        """Return basic statistics about the current collection."""
        count = len(self._documents)
        source_files: set[str] = set()

        for item in self._documents:
            src = item.get("metadata", {}).get("source_file", "")
            if src:
                source_files.add(src)

        return {
            "total_chunks": count,
            "source_files": sorted(source_files),
            "collection_name": self._collection_name,
            "persist_dir": str(self._persist_dir),
            "gemini_embeddings_active": self.is_gemini_active,
        }

    def clear_collection(self) -> None:
        """Clear all stored documents from memory and disk."""
        self._documents = []
        if self._store_file.exists():
            try:
                self._store_file.unlink()
            except Exception as e:
                logger.warning("Could not delete store file: %s", e)
        logger.info("Collection '%s' cleared.", self._collection_name)
