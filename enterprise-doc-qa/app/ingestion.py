"""
Document ingestion module.
Supports PDF, HTML, Markdown, and TXT files.
Extracts text, preserves metadata, and chunks content into searchable passages.
"""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import markdown
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a single text chunk with its metadata."""

    text: str
    metadata: dict = field(default_factory=dict)


class DocumentProcessor:
    """Processes documents of various formats into indexed chunks."""

    SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt", ".json"}

    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_file(self, file_path: str, file_content: Optional[bytes] = None) -> list[Document]:
        """
        Process a single file and return a list of Document chunks.

        Args:
            file_path: Path (or original filename) of the document.
            file_content: Raw bytes of the file. If *None*, the file is read
                          from *file_path* on disk.

        Returns:
            List of Document objects, each representing a text chunk.
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        # Read bytes when not provided directly
        if file_content is None:
            file_content = path.read_bytes()

        filename = path.name

        logger.info("Processing file: %s (type: %s, size: %d bytes)", filename, ext, len(file_content))

        # Dispatch to the appropriate extractor
        if ext == ".pdf":
            sections = self._extract_pdf(file_content, filename)
        elif ext in {".html", ".htm"}:
            sections = self._extract_html(file_content, filename)
        elif ext in {".md", ".markdown"}:
            sections = self._extract_markdown(file_content, filename)
        elif ext == ".json":
            sections = self._extract_json(file_content, filename)
        else:  # .txt
            sections = self._extract_txt(file_content, filename)

        # Chunk each section
        documents: list[Document] = []
        for section_text, section_meta in sections:
            chunks = self.chunk_text(section_text)
            for idx, chunk in enumerate(chunks):
                meta = {**section_meta, "chunk_index": idx}
                documents.append(Document(text=chunk, metadata=meta))

        logger.info("Created %d chunks from %s", len(documents), filename)
        return documents

    def process_files(self, file_paths: list[str]) -> list[Document]:
        """Process multiple files and return combined Document list."""
        all_docs: list[Document] = []
        for fp in file_paths:
            try:
                all_docs.extend(self.process_file(fp))
            except Exception:
                logger.exception("Failed to process %s", fp)
        return all_docs

    def chunk_text(self, text: str) -> list[str]:
        """
        Split *text* into overlapping chunks.

        Uses sentence-aware splitting: tries to break on sentence boundaries
        falling within the chunk window so that passages remain coherent.
        """
        if not text or not text.strip():
            return []

        text = text.strip()
        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size

            # If we haven't reached the end, try to break at a sentence boundary
            if end < len(text):
                # Look for the last sentence-ending punctuation in the window
                boundary = self._find_sentence_boundary(text, start, end)
                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Advance with overlap, aligning start to clean word boundary
            new_start = end - self.chunk_overlap if end - self.chunk_overlap > start else end
            if new_start > 0 and new_start < len(text) and not text[new_start - 1].isspace():
                next_space = text.find(" ", new_start)
                if next_space != -1 and next_space < new_start + 30:
                    new_start = next_space + 1
            start = new_start

        return chunks

    # ------------------------------------------------------------------
    # Private extractors
    # ------------------------------------------------------------------

    def _extract_pdf(self, content: bytes, filename: str) -> list[tuple[str, dict]]:
        """Extract text from a PDF, page by page."""
        import io

        reader = PdfReader(io.BytesIO(content))
        sections: list[tuple[str, dict]] = []

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = self._clean_text(text)
            if text.strip():
                meta = {
                    "source_file": filename,
                    "page": page_num,
                    "section": f"Page {page_num}",
                    "file_type": "pdf",
                }
                sections.append((text, meta))

        if not sections:
            logger.warning("No extractable text found in PDF: %s", filename)

        return sections

    def _extract_html(self, content: bytes, filename: str) -> list[tuple[str, dict]]:
        """Extract text from HTML, grouping by headings."""
        try:
            text_content = content.decode("utf-8")
        except UnicodeDecodeError:
            text_content = content.decode("latin-1")

        soup = BeautifulSoup(text_content, "html.parser")

        # Remove script and style elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        return self._split_by_headings(soup, filename, file_type="html")

    def _extract_markdown(self, content: bytes, filename: str) -> list[tuple[str, dict]]:
        """Convert Markdown to HTML, then extract text grouped by headings."""
        try:
            md_text = content.decode("utf-8")
        except UnicodeDecodeError:
            md_text = content.decode("latin-1")

        html = markdown.markdown(md_text, extensions=["extra", "toc"])
        soup = BeautifulSoup(html, "html.parser")
        return self._split_by_headings(soup, filename, file_type="markdown")

    def _extract_txt(self, content: bytes, filename: str) -> list[tuple[str, dict]]:
        """Extract plain text, splitting on blank-line-delimited sections."""
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")

        text = self._clean_text(text)
        sections: list[tuple[str, dict]] = []

        # Attempt to detect simple heading patterns (lines in ALL CAPS or
        # lines starting with '#')
        current_section = "General"
        current_text_parts: list[str] = []

        for line in text.split("\n"):
            stripped = line.strip()
            # Detect headings: lines that are ALL CAPS and reasonably short,
            # or lines starting with '#'
            if stripped and (
                (stripped.isupper() and 3 < len(stripped) < 120)
                or stripped.startswith("#")
            ):
                # Flush previous section
                if current_text_parts:
                    joined = "\n".join(current_text_parts).strip()
                    if joined:
                        enriched_txt = f"{current_section}\n{joined}" if current_section and current_section != "General" else joined
                        sections.append((
                            enriched_txt,
                            {
                                "source_file": filename,
                                "page": None,
                                "section": current_section,
                                "file_type": "txt",
                            },
                        ))
                current_section = stripped.lstrip("#").strip() or "General"
                current_text_parts = []
            else:
                current_text_parts.append(line)

        # Flush last section
        if current_text_parts:
            joined = "\n".join(current_text_parts).strip()
            if joined:
                enriched_txt = f"{current_section}\n{joined}" if current_section and current_section != "General" else joined
                sections.append((
                    enriched_txt,
                    {
                        "source_file": filename,
                        "page": None,
                        "section": current_section,
                        "file_type": "txt",
                    },
                ))

        if not sections:
            # Fallback: treat the whole file as one section
            if text.strip():
                sections.append((
                    text.strip(),
                    {
                        "source_file": filename,
                        "page": None,
                        "section": "General",
                        "file_type": "txt",
                    },
                ))

        return sections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _split_by_headings(
        self, soup: BeautifulSoup, filename: str, file_type: str
    ) -> list[tuple[str, dict]]:
        """Split parsed HTML/Markdown by heading tags (h1-h6) with hierarchical breadcrumbs."""
        heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
        sections: list[tuple[str, dict]] = []
        heading_levels: dict[int, str] = {}
        current_heading = "General"
        current_parts: list[str] = []

        for element in soup.children:
            tag_name = getattr(element, "name", None)
            if tag_name in heading_tags:
                # Flush previous section
                if current_parts:
                    text = self._clean_text(" ".join(current_parts))
                    if text.strip():
                        enriched_text = f"{current_heading}\n{text}" if current_heading and current_heading != "General" else text
                        sections.append((
                            enriched_text,
                            {
                                "source_file": filename,
                                "page": None,
                                "section": current_heading,
                                "file_type": file_type,
                            },
                        ))
                level = int(tag_name[1])
                heading_levels[level] = element.get_text(strip=True)
                # Clear deeper heading levels
                heading_levels = {lvl: h for lvl, h in heading_levels.items() if lvl <= level}
                current_heading = " > ".join(heading_levels[lvl] for lvl in sorted(heading_levels.keys()))
                current_parts = []
            else:
                txt = element.get_text(separator=" ", strip=True) if hasattr(element, "get_text") else str(element).strip()
                if txt:
                    current_parts.append(txt)

        # Flush last section
        if current_parts:
            text = self._clean_text(" ".join(current_parts))
            if text.strip():
                enriched_text = f"{current_heading}\n{text}" if current_heading and current_heading != "General" else text
                sections.append((
                    enriched_text,
                    {
                        "source_file": filename,
                        "page": None,
                        "section": current_heading,
                        "file_type": file_type,
                    },
                ))

        # Fallback when no headings were found
        if not sections:
            full = self._clean_text(soup.get_text(separator=" ", strip=True))
            if full.strip():
                sections.append((
                    full,
                    {
                        "source_file": filename,
                        "page": None,
                        "section": "General",
                        "file_type": file_type,
                    },
                ))

        return sections

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalise whitespace, fix font kerning/split artifacts, and remove control characters."""
        if not text:
            return ""
        import unicodedata
        text = unicodedata.normalize("NFKD", text)

        # Remove browser print timestamps, URLs, and headers
        text = re.sub(r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*(?:AM|PM)?[^\n]+", " ", text)
        text = re.sub(r"https?://[^\s]+", " ", text)

        # Remove Private Use Area and unprintable control characters
        text = re.sub(r"[\ue000-\uf8ff]", " ", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

        # Fix PDF print split artifacts (common in web-printed PDFs)
        rep = {
            "Micr osoft": "Microsoft", "Azur e": "Azure", "t op": "top",
            "multifact or": "multifactor", "authenticat ion": "authentication",
            "Under stand": "Understand", "w ork": "work", "t echnical": "technical",
            "r esour ces": "resources", "pr oduct": "product", "ser vices": "services",
            "ser vice": "service", "cent er": "center", "ar e": "are", "o f": "of",
            "T eams": "Teams", "P ower": "Power", "S ystem": "System", "S tore": "Store",
            "r equest": "request", "incr eases": "increases", "QUICKST ART": "QUICKSTART",
            "OVERVIE W": "OVERVIEW", "cust omer": "customer", "cust omer s": "customers",
            "Repor ting": "Reporting", "analy tics": "analytics", "Monit oring": "Monitoring",
            "p ayments": "payments", "Downlo ads": "Downloads", "mor e": "more",
            "cer tifications": "certifications", "answ ers": "answers", "r each": "reach",
            "cr edentials": "credentials", "V ersions": "Versions", "Int egration": "Integration",
            "Ser ver": "Server", "gr oups": "groups", "calendar s": "calendars",
            "Migrat e": "Migrate", "star ted": "started", "Generativ e": "Generative",
            "Discov er": "Discover", "What' s": "What's", "y our": "your",
            "t o": "to", "i n": "in", "o n": "on"
        }
        for bad, good in rep.items():
            text = text.replace(bad, good)

        # Unwrap lines broken mid-sentence by PDF column layout
        text = re.sub(r"([a-zA-Z,])\n([a-zA-Z])", r"\1 \2", text)

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _find_sentence_boundary(text: str, start: int, end: int) -> int:
        """Return the position just after the last sentence-ending punctuation
        between *start* and *end*. Returns *start* if none found."""
        window = text[start:end]
        # Walk backwards to find '. ', '! ', '? ', or newline
        for i in range(len(window) - 1, 0, -1):
            if window[i] in ".!?\n" and (i + 1 >= len(window) or window[i + 1] == " "):
                return start + i + 1
        return start
