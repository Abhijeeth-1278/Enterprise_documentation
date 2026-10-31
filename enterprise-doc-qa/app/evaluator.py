"""
Evaluation module for measuring retrieval and answer quality.
Computes Precision@K, Recall@K, MRR, and a groundedness score via LLM judge or lexical overlap.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any

from app.config import settings
from app.retriever import Retriever, RetrievalResult
from app.generator import AnswerGenerator, GenerationResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sample test-set template
# ---------------------------------------------------------------------------

SAMPLE_TEST_SET = [
    {
        "question": "What are the pricing tiers for CloudSync Pro?",
        "expected_answer_keywords": ["starter", "professional", "enterprise"],
        "relevant_doc": "product_guide.md",
        "type": "direct",
    },
    {
        "question": "What is the API rate limit?",
        "expected_answer_keywords": ["rate limit", "requests"],
        "relevant_doc": "product_guide.md",
        "type": "direct",
    },
]


class Evaluator:
    """Evaluates retrieval and answer quality against a labelled test set."""

    def __init__(
        self,
        retriever: Retriever,
        generator: AnswerGenerator,
        api_key: str | None = None,
    ):
        self._retriever = retriever
        self._generator = generator
        self._api_key = api_key or settings.GEMINI_API_KEY
        self.is_gemini_active = bool(self._api_key and not self._api_key.startswith("your-") and len(self._api_key) > 10)
        self._client = None

        if self.is_gemini_active:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
            except Exception as e:
                logger.warning("Could not initialize Gemini Client for Evaluator: %s", e)
                self.is_gemini_active = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_test_set(self, path: str) -> list[dict[str, Any]]:
        """Load a test set from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        logger.info("Loaded %d test questions from %s", len(data), path)
        return data

    def evaluate(
        self,
        test_set: list[dict[str, Any]],
        top_k: int = settings.TOP_K,
    ) -> dict[str, Any]:
        """
        Run the full evaluation pipeline.

        Args:
            test_set: List of test question dicts.
            top_k: Number of passages to retrieve per question.

        Returns:
            A dict containing retrieval metrics, answer quality scores,
            and per-question details.
        """
        details: list[dict[str, Any]] = []
        precision_scores: list[float] = []
        recall_scores: list[float] = []
        reciprocal_ranks: list[float] = []
        groundedness_scores: list[float] = []

        for item in test_set:
            question = item["question"]
            relevant_doc = item.get("relevant_doc", "")
            expected_keywords = item.get("expected_answer_keywords", [])
            q_type = item.get("type", "direct")

            # Retrieve
            retrieval = self._retriever.retrieve(question, top_k=top_k)

            # Generate
            generation = self._generator.generate(question, retrieval)

            # --- Retrieval metrics ---
            p_at_k = self._precision_at_k(retrieval, relevant_doc)
            r_at_k = self._recall_at_k(retrieval, relevant_doc)
            mrr = self._mrr(retrieval, relevant_doc)

            precision_scores.append(p_at_k)
            recall_scores.append(r_at_k)
            reciprocal_ranks.append(mrr)

            # --- Answer quality (groundedness via LLM judge or token overlap) ---
            groundedness = self._judge_groundedness(
                question, generation.answer, retrieval.passages
            )
            groundedness_scores.append(groundedness)

            # --- Keyword match ---
            keyword_hits = self._keyword_match(generation.answer, expected_keywords)
            passed = (r_at_k > 0 or q_type == "unanswerable") and (groundedness >= 0.5)

            details.append({
                "question": question,
                "type": q_type,
                "passed": passed,
                "score": f"{int(groundedness * 100)}%",
                "answer_preview": generation.answer[:250],
                "confidence": generation.confidence,
                "conflict_detected": generation.conflict_detected,
                "precision_at_k": round(p_at_k, 4),
                "recall_at_k": round(r_at_k, 4),
                "mrr": round(mrr, 4),
                "groundedness": round(groundedness, 4),
                "keyword_hits": keyword_hits,
            })

        n = len(test_set) or 1
        p_avg = round(sum(precision_scores) / n, 4)
        r_avg = round(sum(recall_scores) / n, 4)
        mrr_avg = round(sum(reciprocal_ranks) / n, 4)
        g_avg = round(sum(groundedness_scores) / n, 4)
        acc = round(sum(1.0 for d in details if d.get("passed", False)) / n, 4)

        report = {
            "num_questions": len(test_set),
            "precision_at_k": p_avg,
            "recall_at_k": r_avg,
            "mrr": mrr_avg,
            "accuracy": acc,
            "groundedness": g_avg,
            "avg_precision_at_k": p_avg,
            "avg_recall_at_k": r_avg,
            "avg_mrr": mrr_avg,
            "avg_groundedness": g_avg,
            "results": details,
        }

        logger.info(
            "Evaluation complete: P@K=%.4f  R@K=%.4f  MRR=%.4f  Groundedness=%.4f",
            report["avg_precision_at_k"],
            report["avg_recall_at_k"],
            report["avg_mrr"],
            report["avg_groundedness"],
        )
        return report

    @staticmethod
    def create_sample_test_set(output_path: str) -> None:
        """Write the built-in sample test set template to *output_path*."""
        Path(output_path).write_text(
            json.dumps(SAMPLE_TEST_SET, indent=2), encoding="utf-8"
        )
        logger.info("Sample test set written to %s", output_path)

    # ------------------------------------------------------------------
    # Metric helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _precision_at_k(retrieval: RetrievalResult, relevant_doc: str) -> float:
        """Fraction of retrieved passages that come from *relevant_doc*."""
        if not retrieval.metadatas or not relevant_doc:
            return 0.0
        hits = sum(
            1 for m in retrieval.metadatas
            if m.get("source_file", "") == relevant_doc
        )
        return hits / len(retrieval.metadatas)

    @staticmethod
    def _recall_at_k(retrieval: RetrievalResult, relevant_doc: str) -> float:
        """Binary recall: 1.0 if at least one passage from *relevant_doc*."""
        if not retrieval.metadatas or not relevant_doc:
            return 0.0
        for m in retrieval.metadatas:
            if m.get("source_file", "") == relevant_doc:
                return 1.0
        return 0.0

    @staticmethod
    def _mrr(retrieval: RetrievalResult, relevant_doc: str) -> float:
        """Mean Reciprocal Rank: 1/rank of the first relevant passage."""
        if not retrieval.metadatas or not relevant_doc:
            return 0.0
        for i, m in enumerate(retrieval.metadatas, start=1):
            if m.get("source_file", "") == relevant_doc:
                return 1.0 / i
        return 0.0

    def _judge_groundedness(
        self,
        question: str,
        answer: str,
        passages: list[str],
    ) -> float:
        """
        Rate how well the *answer* is grounded in the *passages*.
        Uses Gemini LLM judge if available, with lexical n-gram coverage fallback.
        """
        if not answer or not passages:
            # If answer is explicit refusal ("don't have enough information"), that is 100% grounded!
            if "don't have enough information" in answer.lower():
                return 1.0
            return 0.0

        if "don't have enough information" in answer.lower():
            return 1.0

        if self.is_gemini_active and self._client:
            context = "\n---\n".join(passages[:5])
            prompt = (
                "You are an impartial evaluator. Given a QUESTION, an ANSWER, "
                "and CONTEXT PASSAGES, rate how well the answer is grounded in "
                "the passages on a scale of 0.0 to 1.0.\n\n"
                "- 1.0 = every claim in the answer is supported by the passages.\n"
                "- 0.5 = some claims are supported, others are not.\n"
                "- 0.0 = the answer is entirely unsupported or fabricated.\n\n"
                f"QUESTION: {question}\n\n"
                f"CONTEXT PASSAGES:\n{context}\n\n"
                f"ANSWER: {answer}\n\n"
                "Respond with ONLY a single decimal number between 0.0 and 1.0."
            )
            try:
                response = self._client.models.generate_content(
                    model=settings.GENERATION_MODEL,
                    contents=prompt,
                )
                score_text = (response.text or "").strip()
                match = re.search(r"([0-1]\.\d+|[01])", score_text)
                if match:
                    return float(match.group(1))
            except Exception as e:
                logger.warning("LLM judge failed (%s). Falling back to lexical grounding.", e)

        # Lexical grounding: fraction of substantive answer tokens present in retrieved passages
        system_boilerplate = {
            "source", "page", "section", "according", "document", "cloudsync", "information",
            "answer", "synthesized", "local", "grounding", "engine", "configure", "gemini_api_key",
            "generative", "gemini", "flash", "responses", "based", "here", "steps", "step",
            "recommended", "guidance", "following", "below", "instructions"
        }
        ans_tokens = set(re.findall(r"\w{3,}", answer.lower())) - system_boilerplate
        if not ans_tokens:
            return 1.0

        context_text = " ".join(passages).lower()
        supported = sum(1 for tok in ans_tokens if tok in context_text)
        return min(1.0, max(0.0, supported / len(ans_tokens)))

    @staticmethod
    def _keyword_match(answer: str, keywords: list[str]) -> dict[str, bool]:
        """Check which expected keywords appear in the answer."""
        lower_answer = answer.lower()
        return {kw: kw.lower() in lower_answer for kw in keywords}
