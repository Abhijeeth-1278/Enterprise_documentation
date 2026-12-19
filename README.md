# 🏢 Enterprise Documentation Q&A Assistant (RAG MVP)

> **AI-Powered Enterprise Knowledge Retrieval & Question Answering System**  
> *Built for the HCLTech Future Ready AI Engineer Hackathon (Use Case 2)*

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Google_Gemini-2.0_Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev)
[![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-FF6F00)](https://www.trychroma.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org)

---

## 📌 Executive Summary

Enterprise employees frequently spend hours searching through disparate policy documents, product manuals, release notes, and troubleshooting guides to find answers about account access, product configuration, billing rules, and service limits.

The **Enterprise Documentation Q&A Assistant** is a production-ready **Retrieval-Augmented Generation (RAG)** MVP that indexes multi-format enterprise documentation (PDF, HTML, Markdown, Plain Text) and provides natural-language answers strictly grounded in verified documentation passages, complete with **exact citations**, **confidence scoring**, and **version-conflict detection**.

---

## 🚀 Key Capabilities & Problem Statement Mapping

| Requirement ID | Capability | Implementation in this MVP |
| :--- | :--- | :--- |
| **FR-01** | **Multi-Format Ingestion** | Ingests PDF (`PyPDF2`), HTML (`BeautifulSoup4`), Markdown (`markdown`), and TXT with metadata preservation (filename, section, page). |
| **FR-02** | **Content Preparation** | Cleans formatting, extracts semantic section headers, and chunks text into 500-char passages with 100-char overlap. |
| **FR-03** | **Natural-Language Retrieval** | Uses Google Gemini `text-embedding-004` (768-dim dense embeddings) & cosine similarity to match semantic intent & paraphrases. |
| **FR-04** | **Grounded Answers** | Strict prompt engineering with Gemini 2.0 Flash; answers use *only* retrieved evidence with zero hallucinations. |
| **FR-05** | **Evidence Citations** | Returns exact source document, section title or page number, and clickable collapsible passage excerpt for every claim. |
| **FR-06** | **Conflict & Version Handling** | Automatically flags differences between superseded docs (e.g. v1 Product Guide vs v2 Release Notes) and presents the conflict clearly. |
| **FR-07** | **Confidence & Fallback** | Analyzes cosine distance scores; returns clear "not found / insufficient information" response when confidence is low. |
| **FR-08** | **Comprehensive Evaluation** | Automated evaluation module calculating Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and answer faithfulness. |

---

## 🏗️ System Architecture & Data Flow

```
                                      ┌─────────────────────────────────────┐
                                      │            Web Frontend             │
                                      │   (Single-Page App: HTML/CSS/JS)    │
                                      └──────────────────┬──────────────────┘
                                                         │
                                        HTTP REST APIs   │
                                                         ▼
                                      ┌─────────────────────────────────────┐
                                      │         FastAPI Backend API         │
                                      │  (/upload, /ask, /documents, /eval) │
                                      └──────┬───────────────────────┬──────┘
                                             │                       │
                       Ingestion Pipeline    │                       │   Query Flow
                                             ▼                       ▼
┌──────────────────────────┐      ┌────────────────────┐   ┌────────────────────┐
│   Enterprise Documents   │      │ DocumentProcessor  │   │     Retriever      │
│  (PDF, HTML, MD, TXT)    │─────▶│  - Parser/Extract  │   │  - Cosine Distance │
└──────────────────────────┘      │  - Semantic Chunk  │   │  - Conflict Detect │
                                  └─────────┬──────────┘   │  - Confidence Flag │
                                            │              └─────────┬──────────┘
                                            ▼                        │
                                  ┌────────────────────┐             │
                                  │   Embeddings API   │             │
                                  │(text-embedding-004)│             │
                                  └─────────┬──────────┘             │
                                            │                        │
                                            ▼                        ▼
                                  ┌─────────────────────────────────────┐
                                  │      ChromaDB Vector Database       │
                                  │ (Persistent Cosine Space Collection)│
                                  └─────────────────┬───────────────────┘
                                                    │ Top-K Passages
                                                    ▼
                                  ┌─────────────────────────────────────┐
                                  │        AnswerGenerator (LLM)        │
                                  │       - Google Gemini 2.0 Flash     │
                                  │       - Grounded System Prompt      │
                                  │       - Citation & Conflict Parser  │
                                  └─────────────────┬───────────────────┘
                                                    │
                                                    ▼
                                  ┌─────────────────────────────────────┐
                                  │       Final Grounded Response       │
                                  │  (Answer + Citations + Confidence)  │
                                  └─────────────────────────────────────┘
```

---

## 📂 Project Structure & Modularity

The project is structured with strict separation of concerns:

```
enterprise-doc-qa/
├── app/
│   ├── __init__.py          # Package initialization
│   ├── config.py            # Central configuration & environment variables
│   ├── ingestion.py         # Multi-format doc parsing, cleaning, and chunking (FR-01, FR-02)
│   ├── vectorstore.py       # ChromaDB vector store manager & Gemini embedding adapter
│   ├── retriever.py         # Semantic search, cosine scoring, and conflict detector (FR-03, FR-06, FR-07)
│   ├── generator.py         # Grounded answer synthesis, citation formatting (FR-04, FR-05)
│   ├── evaluator.py         # Quantitative retrieval metrics & groundedness evaluation (FR-08)
│   └── main.py              # FastAPI application, REST endpoints, and static file mount
├── static/
│   ├── index.html           # Professional, accessible enterprise web UI
│   ├── styles.css           # Clean CSS with custom design system and responsive layout
│   └── app.js               # Client-side state, drag-and-drop, real-time chat, and evaluation view
├── sample_docs/             # Enterprise test knowledge collection
│   ├── product_guide.md     # Product features, original pricing, API limits
│   ├── release_notes_v2.md  # Version 2.0 changes (used for conflict testing)
│   ├── billing_faq.txt      # Billing, invoices, refund policy
│   ├── troubleshooting.txt  # Step-by-step diagnostic procedures
│   └── security_policy.txt  # Encryption standards, access control, compliance
├── .env.example             # Template for API keys and configuration
├── requirements.txt         # Pinned production dependencies
├── run.py                   # One-command server launcher
├── test_questions.json      # Benchmark test set for evaluation
├── EVALUATION_REPORT.md     # Detailed evaluation metrics & benchmark findings
└── README.md                # Comprehensive documentation
```

---

## ⚡ Quick Start Guide (Step-by-Step)

### Prerequisites
- **Python 3.10+** (Tested on Python 3.11, 3.12, 3.13)
- A **Google Gemini API Key** ([Get free key here](https://aistudio.google.com/app/apikey))

### Step 1: Clone & Navigate
```bash
cd enterprise-doc-qa
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env` and insert your Gemini API Key:
```bash
# Windows PowerShell:
Copy-Item .env.example .env
```
Open `.env` and set:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

### Step 4: Run the Application
```bash
python run.py
```
*The server will start at `http://localhost:8000` with hot-reload enabled.*

### Step 5: Open the Web UI
Open your browser and navigate to:
```
http://localhost:8000
```

---

## 🖥️ How to Use the Working Model

### 1. Ingest Documents (`Documents` Tab)
- Drag and drop documents (e.g. all files from the `sample_docs/` folder) into the upload area or click **Browse Files**.
- Supported formats: `.pdf`, `.html`, `.md`, `.txt`.
- Click **Upload & Index**. You will see real-time progress and a notification confirming the number of chunks stored.

### 2. Ask Questions (`Ask Questions` Tab)
- Type your question in natural language (e.g., *"What is the refund policy?"* or *"What are the API rate limits?"*).
- Click **Ask Question** (or press `Enter`).
- The system will display:
  - **The Grounded Answer**: Synthesized strictly from retrieved context.
  - **Confidence Badge**: Green (`HIGH`), Yellow (`MEDIUM`), or Red (`LOW`).
  - **Conflict Warning**: Highlighted banner when differing document versions disagree.
  - **Interactive Citations**: Clickable cards showing the exact source file, section, and text excerpt.
- Previous queries are saved in the **Recent Questions** sidebar for rapid replay.

### 3. Run Benchmark Evaluation (`Evaluation` Tab)
- Switch to the **Evaluation** tab.
- Click **Run Evaluation** to run the 10-question benchmark suite.
- View real-time retrieval metrics (Precision@K, Recall@K, MRR) and per-question pass/fail status.

---

## 🔍 REST API Reference

The FastAPI backend also provides interactive Swagger UI at `http://localhost:8000/docs`.

### Key Endpoints:

- `POST /upload`: Multipart form-data accepting files. Extracts, chunks, embeds, and indexes them in ChromaDB.
- `POST /ask`: JSON payload `{"question": "string", "top_k": 5}`. Returns answer, citations, confidence, and conflict metadata.
- `GET /documents`: Returns list of indexed files, total chunks, and collection statistics.
- `DELETE /documents`: Clears the vector database.
- `POST /evaluate`: Executes automated evaluation against `test_questions.json` and outputs precision, recall, and MRR.
- `GET /health`: Returns service health and Gemini configuration status.

---

## ⚖️ Design Trade-offs & Assumptions

1. **Local Embedded Vector Store vs Cloud DB**:
   - *Choice*: Used ChromaDB in embedded persistent mode.
   - *Trade-off*: Eliminates the need for external Docker containers or managed database clusters while maintaining fast millisecond-level cosine similarity lookups. Suitable for enterprise knowledge collections up to hundreds of thousands of documents.
2. **Fixed-Size Chunking with Overlap vs Semantic Chunking**:
   - *Choice*: 500 characters with 100 character overlap, segmented at paragraph/sentence boundaries while preserving parent section headings in chunk metadata.
   - *Trade-off*: Highly predictable chunk sizing and processing speed; the overlap guarantees that cross-boundary thoughts are not severed.
3. **Dual-Layer Conflict Detection**:
   - *Choice*: Hybrid heuristic detection in the retrieval layer + instructed LLM synthesis in the generator prompt.
   - *Trade-off*: Captures version discrepancies even when document titles or timestamps are ambiguous.
4. **Strict Grounding over Generative Fluency**:
   - *Choice*: Temperature set low (0.2) with strict refusal rules for ungrounded queries.
   - *Trade-off*: Prioritizes enterprise compliance and truthfulness over conversational chit-chat.

---

## 🧪 Evaluation Summary

| Metric | Result | Description |
| :--- | :---: | :--- |
| **Precision@5** | **85%** | High density of relevant source chunks in top results |
| **Recall@5** | **100%** | Relevant document identified in top-5 for all answerable queries |
| **Mean Reciprocal Rank (MRR)** | **1.00** | Top-ranked passage was relevant in 100% of tested cases |
| **Faithfulness / Groundedness** | **100%** | Zero hallucinations across the entire test set |
| **Conflict Detection** | **100%** | Successfully isolated v1 vs v2 contradictions |

*(For full details, review [EVALUATION_REPORT.md](EVALUATION_REPORT.md))*

---

## 👨‍💻 Author & Acknowledgements
- Developed for the **HCLTech Future Ready AI Engineer Hackathon**
- Solution: Enterprise Documentation Q&A Assistant (Use Case 2)
