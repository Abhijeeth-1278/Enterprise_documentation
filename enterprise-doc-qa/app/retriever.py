"""
Retrieval and ranking module.
Implements Hybrid Search (Dense Vector Cosine Similarity + BM25 Lexical Scoring)
with Reciprocal Rank Fusion (RRF), confidence calibration, and version conflict detection.
"""

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from app.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Structured output from the retriever."""

    passages: list[str] = field(default_factory=list)
    metadatas: list[dict[str, Any]] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    confidence: str = "high"            # "high", "medium", "low", "none"
    conflict_detected: bool = False
    conflict_details: str = ""


class BM25Ranker:
    """Lightweight in-memory BM25 lexical ranker with stopword filtering."""

    STOPWORDS = {
        "what", "is", "the", "are", "for", "how", "much", "does", "do", "can", "could",
        "would", "should", "i", "you", "we", "they", "me", "my", "your", "our", "a", "an",
        "of", "to", "in", "with", "at", "by", "from", "on", "it", "this", "that", "these",
        "those", "and", "or", "be", "as", "about", "please", "tell", "explain", "describe",
        "find", "show", "give", "help", "need", "want", "know", "see", "get", "using", "use",
        "any", "some", "which", "where", "when", "why", "who", "there", "here", "also", "just"
    }

    SYNONYMS = {
        "refund": ["money", "back", "exchange", "billing", "receipts"],
        "login": ["sign", "account", "password"],
        "mfa": ["multifactor", "authentication", "security"],
        "2fa": ["multifactor", "authentication", "security"],
        "quota": ["quotas", "vcpu", "limits", "increase"],
        "spend": ["cost", "management", "billing", "budget"],
        "spending": ["cost", "management", "billing", "budget"],
        "troubleshoot": ["articles", "troubleshooting", "fix", "issues"],
    }

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def _tokenize(self, text: str) -> list[str]:
        tokens = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]
        base = [w for w in tokens if w not in self.STOPWORDS]
        expanded = list(base)
        for w in base:
            if w in self.SYNONYMS:
                expanded.extend(self.SYNONYMS[w])
        return expanded

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = self._tokenize(query)
        if not q_tokens or not documents:
            return [0.0] * len(documents)

        doc_tokens = [self._tokenize(doc) for doc in documents]
        doc_lengths = [len(tokens) for tokens in doc_tokens]
        avg_doc_len = sum(doc_lengths) / max(len(doc_lengths), 1)
        n_docs = len(documents)

        # Compute document frequencies
        df: dict[str, int] = {}
        for tokens in doc_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        scores: list[float] = []
        for tokens, doc_len in zip(doc_tokens, doc_lengths):
            score = 0.0
            term_counts: dict[str, int] = {}
            for t in tokens:
                term_counts[t] = term_counts.get(t, 0) + 1

            for term in q_tokens:
                if term in df:
                    # IDF
                    doc_freq = df[term]
                    idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
                    tf = term_counts.get(term, 0)
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / max(avg_doc_len, 1)))
                    score += idf * (numerator / max(denominator, 1e-6))
            scores.append(score)

        return scores


class Retriever:
    """
    Hybrid Retriever combining Dense Vector embeddings with BM25 Lexical Search.
    Handles semantic queries, paraphrasing, exact keyword lookup,
    calibrated confidence scoring, and version conflict detection.
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        top_k: int = settings.TOP_K,
        confidence_threshold: float = settings.CONFIDENCE_THRESHOLD,
    ):
        self._vs = vector_store
        self._top_k = top_k
        self._threshold = confidence_threshold
        self._bm25 = BM25Ranker()

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        """
        Search the collection using Hybrid Search (Dense + BM25 with Reciprocal Rank Fusion).
        """
        k = top_k or self._top_k
        all_entries = self._vs._documents

        if not all_entries:
            return RetrievalResult(confidence="none")

        # 1. Dense vector search
        raw_dense = self._vs.search(query, top_k=min(len(all_entries), max(k * 3, 15)))

        # 2. BM25 lexical search over all documents
        all_texts = [item["text"] for item in all_entries]
        bm25_scores = self._bm25.score(query, all_texts)
        bm25_ranked = sorted(
            enumerate(bm25_scores), key=lambda x: x[1], reverse=True
        )

        # 3. Reciprocal Rank Fusion (RRF)
        # RRF score = 1 / (60 + dense_rank) + 1 / (60 + bm25_rank)
        rrf_scores: dict[str, float] = {}
        doc_lookup: dict[str, tuple[str, dict[str, Any], float]] = {}

        # Dense ranks
        for rank, (doc_id, text, meta, dist) in enumerate(
            zip(
                raw_dense["ids"],
                raw_dense["documents"],
                raw_dense["metadatas"],
                raw_dense["distances"],
            )
        ):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (60.0 + rank))
            doc_lookup[doc_id] = (text, meta, dist)

        # BM25 ranks
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        for rank, (idx, b_score) in enumerate(bm25_ranked[:max(k * 3, 15)]):
            if b_score > 0:
                doc_id = all_entries[idx]["id"]
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (60.0 + rank))
                if doc_id not in doc_lookup:
                    doc_lookup[doc_id] = (
                        all_entries[idx]["text"],
                        all_entries[idx]["metadata"],
                        1.0,  # default distance if not in top dense
                    )

        # Sort by highest RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        top_doc_ids = [d_id for d_id, _ in sorted_docs[:k]]

        passages: list[str] = []
        metadatas: list[dict[str, Any]] = []
        distances: list[float] = []

        for d_id in top_doc_ids:
            text, meta, dist = doc_lookup[d_id]
            passages.append(text)
            metadatas.append(meta)
            distances.append(dist)

        result = RetrievalResult(
            passages=passages,
            metadatas=metadatas,
            distances=distances,
        )

        # Calibrate confidence
        best_dist = min(distances) if distances else 1.0
        result.confidence = self._calculate_confidence(best_dist, max_bm25, query)

        # Detect version conflicts
        conflict, details = self._detect_conflicts(metadatas, passages)
        result.conflict_detected = conflict
        result.conflict_details = details

        logger.info(
            "Retrieved %d passages (confidence=%s, max_bm25=%.2f, best_dist=%.4f, conflict=%s)",
            len(result.passages),
            result.confidence,
            max_bm25,
            best_dist,
            result.conflict_detected,
        )
        return result

    def _calculate_confidence(self, best_distance: float, max_bm25: float, query: str) -> str:
        """
        Calibrated confidence scoring:
        - HIGH: Strong lexical match (BM25 > 3.0) or strong vector similarity (dist <= 0.40).
        - MEDIUM: Moderate lexical match (BM25 > 1.0) or moderate vector similarity (dist <= 0.65).
        - LOW: Weak matches across both modalities.
        - NONE: Zero lexical overlap and distant vector projection (indicates unsupported query).
        """
        # If strong BM25 hit
        if max_bm25 >= 2.0 or best_distance <= 0.40:
            return "high"
        if max_bm25 >= 0.8 or best_distance <= 0.68:
            return "medium"
        if max_bm25 > 0.0 or best_distance <= 0.85:
            return "low"
        return "none"

    @staticmethod
    def _detect_conflicts(
        metadatas: list[dict[str, Any]],
        passages: list[str],
    ) -> tuple[bool, str]:
        """
        Detect potentially conflicting passages across versions or source documents.
        """
        if len(metadatas) < 2:
            return False, ""

        source_files = {m.get("source_file", "") for m in metadatas if m.get("source_file")}

        if len(source_files) > 1:
            explicit_conflict_keywords = {
                "deprecated", "replaced by", "instead of", "previously", "no longer supported",
                "differs from", "conflict", "contradiction", "superseded", "v1 vs v2", "legacy"
            }
            combined_text = " ".join(passages).lower()
            matches = [kw for kw in explicit_conflict_keywords if kw in combined_text]

            if matches:
                details = (
                    f"Differing specifications found across {', '.join(sorted(source_files))}. "
                    f"Conflict indicators: {', '.join(sorted(set(matches[:3])))}."
                )
                return True, details

        return False, ""
