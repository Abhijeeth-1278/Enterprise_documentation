"""
FastAPI application for the Enterprise Documentation Q&A Assistant.
Provides endpoints for document upload, Q&A, evaluation, and management.
"""

import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import settings
from app.ingestion import DocumentProcessor
from app.vectorstore import VectorStoreManager
from app.retriever import Retriever
from app.generator import AnswerGenerator
from app.evaluator import Evaluator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Enterprise Documentation Q&A Assistant",
    description=(
        "RAG-powered Q&A system that answers questions grounded in "
        "enterprise documents with citations and conflict detection."
    ),
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files – serve frontend assets from the `static/` directory
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ---------------------------------------------------------------------------
# Lazy-initialised singletons (created on first use so that startup doesn't
# crash if GEMINI_API_KEY isn't set yet)
# ---------------------------------------------------------------------------

_processor: DocumentProcessor | None = None
_vector_store: VectorStoreManager | None = None
_retriever: Retriever | None = None
_generator: AnswerGenerator | None = None


def _get_processor() -> DocumentProcessor:
    global _processor
    if _processor is None:
        _processor = DocumentProcessor()
    return _processor


def _get_vector_store() -> VectorStoreManager:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreManager()
    return _vector_store


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever(vector_store=_get_vector_store())
    return _retriever


def _get_generator() -> AnswerGenerator:
    global _generator
    if _generator is None:
        _generator = AnswerGenerator()
    return _generator


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = "user"
    content: str


class AskRequest(BaseModel):
    question: str
    history: list[ChatMessage] = []
    top_k: int | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[dict[str, str]]
    confidence: str
    conflict_detected: bool
    conflict_details: str
    suggested_followups: list[str] = []


class UploadResponse(BaseModel):
    message: str
    files_processed: int
    total_chunks: int


class DocumentsResponse(BaseModel):
    total_chunks: int
    source_files: list[str]
    collection_name: str


class EvalRequest(BaseModel):
    test_set_path: str | None = None


class HealthResponse(BaseModel):
    status: str
    gemini_configured: bool
    collection_chunks: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend index.html at the root URL."""
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Enterprise Documentation Q&A Assistant API is running. Visit /docs for Swagger UI."}


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Health check endpoint."""
    gemini_ok = bool(settings.GEMINI_API_KEY)
    chunks = 0
    try:
        chunks = _get_vector_store().get_collection_stats()["total_chunks"]
    except Exception:
        pass
    return HealthResponse(
        status="healthy",
        gemini_configured=gemini_ok,
        collection_chunks=chunks,
    )


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: list[UploadFile] = File(...)):
    """
    Upload one or more documents (PDF, HTML, MD, TXT).
    Files are processed, chunked, embedded, and stored in the vector store.
    """
    processor = _get_processor()
    vs = _get_vector_store()

    all_docs = []
    files_processed = 0

    for upload_file in files:
        raw_name = upload_file.filename or "unknown"
        filename = Path(raw_name).name
        try:
            content = await upload_file.read()
            docs = processor.process_file(filename, file_content=content)
            all_docs.extend(docs)
            files_processed += 1
        except ValueError as exc:
            logger.warning("Skipping %s: %s", filename, exc)
        except Exception:
            logger.exception("Failed to process %s", filename)

    if not all_docs:
        raise HTTPException(
            status_code=400,
            detail="No documents could be processed. Check file formats.",
        )

    added = vs.add_documents(all_docs)

    return UploadResponse(
        message=f"Successfully processed {files_processed} file(s).",
        files_processed=files_processed,
        total_chunks=added,
    )


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
def ask_question(request: AskRequest):
    """
    Ask a question against the indexed documents.
    Returns a grounded answer with citations, confidence, and conflict info.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    retriever = _get_retriever()
    generator = _get_generator()

    retrieval = retriever.retrieve(request.question, top_k=request.top_k)
    hist_dicts = [{"role": m.role, "content": m.content} for m in request.history]
    result = generator.generate(request.question, retrieval, history=hist_dicts)

    return AskResponse(
        answer=result.answer,
        citations=result.citations,
        confidence=result.confidence,
        conflict_detected=result.conflict_detected,
        conflict_details=result.conflict_details,
        suggested_followups=result.suggested_followups,
    )


@app.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
def list_documents():
    """List indexed documents and collection statistics."""
    stats = _get_vector_store().get_collection_stats()
    return DocumentsResponse(
        total_chunks=stats["total_chunks"],
        source_files=stats["source_files"],
        collection_name=stats["collection_name"],
    )


@app.delete("/documents", tags=["Documents"])
def clear_documents():
    """Delete all indexed documents from the vector store."""
    global _vector_store, _retriever
    _get_vector_store().clear_collection()
    # Reset the retriever so it picks up the fresh collection
    _retriever = None
    return {"message": "All documents have been cleared."}


@app.post("/evaluate", tags=["Evaluation"])
def run_evaluation(request: EvalRequest | None = None):
    """
    Run evaluation on a labelled test set.
    If no path is provided, defaults to ``test_questions.json`` in the project root.
    """
    retriever = _get_retriever()
    generator = _get_generator()
    evaluator = Evaluator(retriever=retriever, generator=generator)

    test_path = (request.test_set_path if request and request.test_set_path else None) or str(
        Path(__file__).resolve().parent.parent / "test_questions.json"
    )

    if not Path(test_path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"Test set file not found: {test_path}",
        )

    test_set = evaluator.load_test_set(test_path)
    report = evaluator.evaluate(test_set)
    return report
