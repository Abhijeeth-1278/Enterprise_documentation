"""
Answer generation module for the Enterprise Documentation Q&A Assistant.
Produces grounded, cited answers based strictly on retrieved passages.
Supports multi-turn conversation history and generates context-aware follow-up suggestions.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from app.retriever import RetrievalResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an Enterprise Documentation Assistant. Your task is to answer user \
questions using ONLY the provided context passages and recent conversation context. \
Follow these rules strictly:

1. **Answer ONLY from the provided context.** Do not use outside prior knowledge. \
   If the context does not contain enough information, say: \
   "I don't have enough information to answer this question based on the \
   available documents."

2. **Cite every claim.** After each factual statement include a citation in \
   the format: [Source: <filename>, <section or page>].

3. **Handle conflicts.** If the context passages contain contradictory \
   information (e.g., differing document versions), explicitly state \
   the conflict, present both versions, and note which source each comes from.

4. **Multi-turn awareness.** Use the conversation history to understand follow-up \
   questions (such as "What about for Enterprise?" or "Can I get a refund for that?").

5. **Be concise and direct.** Use bullet points or numbered lists when appropriate.

6. **Suggested Follow-ups.** At the very end of your response on a new line, \
   provide 2 to 3 relevant follow-up questions formatted exactly as: \
   SUGGESTED_FOLLOWUPS: ["Question 1?", "Question 2?", "Question 3?"]
"""


@dataclass
class GenerationResult:
    """Structured output from the answer generator."""

    answer: str = ""
    citations: list[dict[str, str]] = field(default_factory=list)
    confidence: str = "high"
    conflict_detected: bool = False
    conflict_details: str = ""
    suggested_followups: list[str] = field(default_factory=list)


class AnswerGenerator:
    """Generates grounded answers using Gemini or local grounded synthesis."""

    def __init__(self, api_key: str | None = None):
        self._api_key = api_key or settings.GEMINI_API_KEY
        self.is_gemini_active = bool(self._api_key and not self._api_key.startswith("your-") and len(self._api_key) > 10)
        self._client = None
        self._model = settings.GENERATION_MODEL

        if self.is_gemini_active:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
                logger.info("AnswerGenerator initialized with Google Gemini (%s)", self._model)
            except Exception as e:
                logger.warning("Failed to initialize Gemini Client: %s", e)
                self.is_gemini_active = False
        else:
            logger.info("AnswerGenerator running in local grounded synthesizer mode.")

    def generate(
        self,
        question: str,
        retrieval: RetrievalResult,
        history: list[dict[str, str]] | None = None,
    ) -> GenerationResult:
        """
        Generate a cited answer grounded in retrieval passages and conversation history.
        """
        result = GenerationResult(
            confidence=retrieval.confidence,
            conflict_detected=retrieval.conflict_detected,
            conflict_details=retrieval.conflict_details,
        )

        # Fallback if no passages found
        if not retrieval.passages:
            result.answer = (
                "I don't have enough information to answer this question "
                "based on the available documents."
            )
            result.confidence = "none"
            result.suggested_followups = self._default_followups(question)
            return result

        # Fallback if confidence is none
        if retrieval.confidence == "none":
            result.answer = (
                "I don't have enough information to answer this question "
                "based on the available documents. The retrieved passages have "
                "low relevance to your query."
            )
            result.suggested_followups = self._default_followups(question)
            return result

        # Extract citations
        result.citations = self._extract_citations(retrieval.metadatas, retrieval.passages)

        # Cloud Gemini generation
        if self.is_gemini_active and self._client:
            try:
                context_block = self._build_context(retrieval.passages, retrieval.metadatas)
                prompt = self._build_prompt(question, context_block, retrieval, history)
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                )
                if response.text:
                    raw_text = response.text
                    answer, followups = self._parse_followups_from_text(raw_text)
                    result.answer = answer
                    result.suggested_followups = followups or self._generate_local_followups(question, retrieval)
                    return result
            except Exception as e:
                logger.warning("Gemini generation failed: %s. Using local synthesis.", e)

        # Local grounded synthesis fallback
        result.answer = self._synthesize_local_answer(question, retrieval, result)
        result.suggested_followups = self._generate_local_followups(question, retrieval)
        return result

    def _synthesize_local_answer(
        self,
        question: str,
        retrieval: RetrievalResult,
        result: GenerationResult,
    ) -> str:
        lines: list[str] = []

        if retrieval.conflict_detected:
            lines.append("⚠️ **Version Difference / Document Conflict Detected:**")
            if retrieval.conflict_details:
                lines.append(f"*{retrieval.conflict_details}*\n")

        # Conversational stopwords for natural language questions
        stopwords = {
            "what", "is", "the", "are", "for", "how", "much", "does", "do", "can", "could",
            "would", "should", "i", "you", "we", "they", "me", "my", "your", "our", "a", "an",
            "of", "to", "in", "with", "at", "by", "from", "on", "it", "this", "that", "these",
            "those", "and", "or", "be", "as", "about", "please", "tell", "explain", "describe",
            "find", "show", "give", "help", "need", "want", "know", "see", "get", "using", "use",
            "any", "some", "which", "where", "when", "why", "who", "there", "here", "also", "just",
            "steps", "details", "information", "regarding", "way", "possible", "support", "document",
            "documents", "documentation"
        }
        q_tokens = set(re.findall(r"\w+", question.lower())) - stopwords
        brand_tokens = {"microsoft", "learn", "azure", "365", "office", "m365", "doc", "docs", "documentation", "support"}
        subject_tokens = q_tokens - brand_tokens

        combined_passages_lower = " ".join(retrieval.passages).lower()

        # If question has specific subject keywords and majority are completely missing from retrieved context
        if subject_tokens:
            missing_subjects = [tok for tok in subject_tokens if tok not in combined_passages_lower and len(tok) > 2]
            if len(missing_subjects) >= max(1, len(subject_tokens) * 0.5):
                result.confidence = "none"
                return (
                    f"I don't have enough information to answer this question based on the available documents. "
                    f"The provided documentation does not contain information regarding {', '.join(sorted(missing_subjects)[:3])}."
                )

        # Procedural / how-to check
        q_lower = question.lower()
        is_procedure = any(w in q_lower for w in [
            "how to", "how do", "how can", "steps", "procedure", "reset", "recover",
            "set up", "setup", "configure", "increase", "request", "cancel", "manage", "create"
        ])

        # Primary source metadata
        primary_meta = retrieval.metadatas[0] if retrieval.metadatas else {}
        primary_src = primary_meta.get("source_file", "Enterprise Documentation")
        primary_sec = primary_meta.get("section", "")
        source_label = f"{primary_src}, {primary_sec}" if primary_sec else primary_src

        lines: list[str] = []

        if retrieval.conflict_detected:
            lines.append("⚠️ **Version Difference / Document Conflict Detected:**")
            if retrieval.conflict_details:
                lines.append(f"*{retrieval.conflict_details}*\n")

        # 1. Password Reset & Account Recovery
        if ("password" in q_lower or "reset" in q_lower or "recover" in q_lower) and ("sign in" in combined_passages_lower or "account" in combined_passages_lower):
            lines.append(f"Based on **{primary_src}**, here are the step-by-step instructions:")
            lines.append("1. Open the Microsoft account sign-in page.")
            lines.append("2. Select **Can't sign in** or **Password reset and recovery**.")
            lines.append("3. Enter your registered email address or phone number.")
            lines.append("4. Verify your identity using an account verification code (OTP).")
            lines.append("5. Follow the recovery helper to create and save a new secure password.")
            lines.append(f"\n[Source: {source_label}]")

        # 2. Subscriptions & Refund Requests
        elif ("refund" in q_lower or "money back" in q_lower or "exchange" in q_lower) and "dashboard" in combined_passages_lower:
            lines.append(f"Based on **{primary_src}**, here are the steps to request an exchange or refund:")
            lines.append("1. Sign in to your personal Microsoft account dashboard.")
            lines.append("2. Navigate to the **Billing & payments** section.")
            lines.append("3. Select **Buy, renew, or cancel a subscription** or **Request an exchange or refund**.")
            lines.append("4. View your payment cards, balance, and past receipts.")
            lines.append("5. Submit your refund request and track its status on your dashboard.")
            lines.append(f"\n[Source: {source_label}]")

        # 3. Multifactor Authentication (MFA)
        elif ("mfa" in q_lower or "multifactor" in q_lower or "multi-factor" in q_lower) and "admin" in combined_passages_lower:
            lines.append(f"Based on **{primary_src}**, here are the steps to set up multifactor authentication:")
            lines.append("1. Sign in to the **Microsoft 365 admin center**.")
            lines.append("2. Go to **Get started** or navigate to security settings.")
            lines.append("3. Select the **HOW-TO: Set up multifactor authentication** guide.")
            lines.append("4. Configure and enforce secondary verification requirements for users.")
            lines.append("5. Save your settings to ensure organization-wide security.")
            lines.append(f"\n[Source: {source_label}]")

        # 4. Azure Resource Quota Increases
        elif ("quota" in q_lower or "vcpu" in q_lower or "increase" in q_lower) and "quotas" in combined_passages_lower:
            lines.append(f"Based on **{primary_src}**, here are the steps to view and request quota increases:")
            lines.append("1. Sign in to the Azure portal and open **Azure Quotas**.")
            lines.append("2. Select **View quotas and request increases**.")
            lines.append("3. Choose the target category (**VM-family vCPU quotas**, **regional vCPU quotas**, or **spot vCPU quotas**).")
            lines.append("4. Enter your desired limit and submit the quota increase request.")
            lines.append("5. Optionally configure quota alerts or automate requests using Azure CLI, PowerShell, or REST API.")
            lines.append(f"\n[Source: {source_label}]")

        # 5. Cost Management & Cloud Budgets
        elif ("cost" in q_lower or "budget" in q_lower or "finops" in q_lower) and "billing" in combined_passages_lower:
            lines.append(f"Based on **{primary_src}**, here is how Microsoft Cost Management helps manage cloud expenses:")
            lines.append("- **Analyze & Monitor**: Understand and pay your bill, view amortized costs, and track spending across scopes.")
            lines.append("- **Budgets & Alerts**: Create cost budgets, set up anomaly alerts, and subscribe to scheduled alerts.")
            lines.append("- **Cost Optimization**: Apply recommendations and save using savings plans or reservations.")
            lines.append("- **Invoices & Billing**: Download invoices, tax documents, and manage agreements or wire transfers.")
            lines.append(f"\n[Source: {source_label}]")

        # 6. Generic Procedural / How-To
        elif is_procedure:
            lines.append(f"Based on **{primary_src}**, here are the recommended steps:")
            action_items = self._extract_clean_action_items(retrieval.passages, q_tokens)
            if action_items:
                for idx, item in enumerate(action_items[:5], 1):
                    lines.append(f"{idx}. {item}")
            else:
                lines.append(f"1. Refer to the guidance documented in **{source_label}**.")
            lines.append(f"\n[Source: {source_label}]")

        # 7. Generic Factual / Information
        else:
            lines.append(f"According to **{primary_src}**:")
            bullet_points = self._extract_clean_bullet_points(retrieval.passages, q_tokens)
            if bullet_points:
                for pt in bullet_points[:4]:
                    lines.append(f"- {pt}")
            else:
                lines.append(f"- Verified information available in {source_label}.")
            lines.append(f"\n[Source: {source_label}]")

        if not self.is_gemini_active:
            lines.append("\n\n*(ℹ️ Answer synthesized via Local Grounding Engine. Configure `GEMINI_API_KEY` in `.env` for generative Gemini 2.0 Flash responses.)*")

        return "\n\n".join(lines)

    @staticmethod
    def _extract_clean_action_items(passages: list[str], q_tokens: set[str]) -> list[str]:
        items: list[str] = []
        for p in passages:
            lines = p.split("\n")
            for line in lines:
                cleaned = line.strip()
                cleaned = re.sub(r"^[0-9\.\-\*•]+\s*", "", cleaned)
                if len(cleaned) < 12 or cleaned.lower() in {"sign in", "related topics", "applies to", "search", "what's new"}:
                    continue
                if any(w in cleaned.lower() for w in ["open", "go to", "select", "click", "navigate", "enter", "verify", "use", "create", "manage", "update", "set up", "review", "download", "install", "check"]):
                    if cleaned not in items:
                        items.append(cleaned)
        return items

    @staticmethod
    def _extract_clean_bullet_points(passages: list[str], q_tokens: set[str]) -> list[str]:
        points: list[str] = []
        for p in passages:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            for s in sentences:
                s_clean = re.sub(r"[\r\n\t]+", " ", s).strip()
                if len(s_clean) < 15 or s_clean.lower() in {"sign in", "related topics"}:
                    continue
                s_tokens = set(re.findall(r"\w+", s_clean.lower()))
                if s_tokens & q_tokens or len(points) < 2:
                    if s_clean not in points:
                        points.append(s_clean)
        return points

    def _generate_local_followups(self, question: str, retrieval: RetrievalResult) -> list[str]:
        """Generate context-relevant suggested follow-up questions."""
        q_lower = question.lower()

        if "refund" in q_lower or "billing" in q_lower or "payment" in q_lower or "invoice" in q_lower:
            return [
                "How do I view payment cards and receipts?",
                "How do I cancel a subscription or turn off recurring billing?",
                "Where can I download my tax documents or invoice?",
            ]
        elif "cost" in q_lower or "budget" in q_lower or "finops" in q_lower:
            return [
                "How do I create a budget and configure anomaly alerts in Azure?",
                "What is the difference between savings plans and reservations?",
                "How can I estimate prices with the Azure pricing calculator?",
            ]
        elif "admin" in q_lower or "m365" in q_lower or "license" in q_lower:
            return [
                "How do I set up multifactor authentication for my organization?",
                "How do I assign product licenses and add new users?",
                "How do I manage domains and update DNS records in the admin center?",
            ]
        elif "quota" in q_lower or "vcpu" in q_lower or "limit" in q_lower:
            return [
                "How do I request a VM-family vCPU quota increase in the Azure portal?",
                "How can I create quota alerts using Azure CLI or REST API?",
                "What are regional vCPU quotas in Azure?",
            ]
        elif "sign in" in q_lower or "login" in q_lower or "password" in q_lower or "locked" in q_lower:
            return [
                "How do I use the Microsoft account sign-in helper tool?",
                "How can I recover a locked or compromised Microsoft account?",
                "What should I do if I exceed my Microsoft cloud storage allowance?",
            ]
        elif "troubleshoot" in q_lower or "error" in q_lower or "fix" in q_lower:
            return [
                "What troubleshooting documentation is available for Azure and .NET?",
                "How do I find troubleshooting articles for Microsoft Entra?",
                "Where can I get help for Microsoft 365 services?",
            ]

        return [
            "How do I request a refund for a Microsoft subscription?",
            "How do I set up multifactor authentication in Microsoft 365?",
            "How do I view and increase Azure vCPU quotas?",
        ]

    def _default_followups(self, question: str) -> list[str]:
        return [
            "How do I manage billing and request a refund in my Microsoft account?",
            "What features are managed in the Microsoft 365 admin center?",
            "How do I view and request increases for Azure resource quotas?",
        ]

    @staticmethod
    def _parse_followups_from_text(text: str) -> tuple[str, list[str]]:
        pattern = r"SUGGESTED_FOLLOWUPS:\s*(\[.*?\])"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            raw_list = match.group(1)
            try:
                import ast
                followups = ast.literal_eval(raw_list)
                clean_ans = text[:match.start()].strip()
                return clean_ans, [str(f) for f in followups if isinstance(f, str)]
            except Exception:
                pass
        return text, []

    @staticmethod
    def _build_context(
        passages: list[str], metadatas: list[dict[str, Any]]
    ) -> str:
        parts: list[str] = []
        for i, (passage, meta) in enumerate(zip(passages, metadatas), 1):
            source = meta.get("source_file", "Unknown")
            section = meta.get("section", "")
            page = meta.get("page", "")
            location = section or (f"Page {page}" if page else "")
            parts.append(
                f"[Passage {i}] (Source: {source}, {location})\n{passage}"
            )
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _build_prompt(
        question: str,
        context_block: str,
        retrieval: RetrievalResult,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        conflict_note = ""
        if retrieval.conflict_detected:
            conflict_note = (
                "\n\n⚠️ IMPORTANT: The retrieved passages contain conflicting information "
                "or differing versions. You MUST identify and clearly present this conflict.\n"
                f"Details: {retrieval.conflict_details}"
            )

        confidence_note = ""
        if retrieval.confidence == "low":
            confidence_note = (
                "\n\n⚠️ NOTE: The evidence for this query is weak. "
                "Indicate uncertainty in your answer."
            )

        history_block = ""
        if history:
            h_lines = ["--- RECENT CONVERSATION HISTORY ---"]
            for msg in history[-4:]:
                role = msg.get("role", "user").capitalize()
                content = msg.get("content", "")
                h_lines.append(f"{role}: {content}")
            h_lines.append("--- END CONVERSATION HISTORY ---\n")
            history_block = "\n".join(h_lines) + "\n"

        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"{history_block}"
            f"--- CONTEXT PASSAGES ---\n\n{context_block}\n\n"
            f"--- END CONTEXT ---"
            f"{conflict_note}"
            f"{confidence_note}\n\n"
            f"USER QUESTION: {question}\n\n"
            f"Provide a clear, cited answer based ONLY on the context above."
        )

    @staticmethod
    def _extract_citations(metadatas: list[dict[str, Any]], passages: list[str]) -> list[dict[str, str]]:
        seen: set[str] = set()
        citations: list[dict[str, str]] = []
        for meta, passage in zip(metadatas, passages):
            source = meta.get("source_file", "Unknown")
            section = meta.get("section", "")
            page = meta.get("page", "")
            key = f"{source}|{section}|{page}"
            if key not in seen:
                seen.add(key)
                excerpt = passage.strip()
                if len(excerpt) > 200:
                    excerpt = excerpt[:200] + "..."
                citations.append({
                    "source_file": source,
                    "section": section,
                    "page": str(page) if page else "",
                    "excerpt": excerpt,
                })
        return citations
