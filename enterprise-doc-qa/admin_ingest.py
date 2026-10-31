"""
Administrative CLI tool for Enterprise Documentation Ingestion.
Allows administrators to ingest files or entire directories into the RAG vector store,
inspect collection statistics, or clear the index.
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.config import settings
from app.ingestion import DocumentProcessor
from app.vectorstore import VectorStoreManager


def print_banner():
    print("=" * 65)
    print("  Enterprise Doc Q&A Assistant - Admin Ingestion CLI")
    print(f"  Storage Directory: {settings.CHROMA_PERSIST_DIR}")
    print("=" * 65)


def cmd_stats(vs: VectorStoreManager):
    stats = vs.get_collection_stats()
    print("\nCollection Statistics:")
    print(f"  Total Indexed Chunks: {stats['total_chunks']}")
    print(f"  Source Documents ({len(stats['source_files'])}):")
    for f in stats["source_files"]:
        print(f"    - {f}")
    print(f"  Gemini Cloud Active:  {stats.get('gemini_embeddings_active', False)}")
    print()


def cmd_clear(vs: VectorStoreManager):
    confirm = input("Are you sure you want to delete all indexed documents? [y/N]: ").strip().lower()
    if confirm == "y":
        vs.clear_collection()
        print("[SUCCESS] Vector database cleared successfully.")
    else:
        print("Cancelled.")


def cmd_ingest_file(path_str: str, proc: DocumentProcessor, vs: VectorStoreManager):
    file_path = Path(path_str)
    if not file_path.exists():
        print(f"[ERROR] File not found: {path_str}")
        return

    print(f"\nProcessing file: {file_path.name}...")
    try:
        docs = proc.process_file(str(file_path))
        print(f"   Extracted {len(docs)} chunks. Embedding and saving to index...")
        added = vs.add_documents(docs)
        print(f"[SUCCESS] Successfully indexed {added} chunks from '{file_path.name}'.")
    except Exception as e:
        print(f"[ERROR] Ingestion failed: {e}")


def cmd_ingest_dir(dir_str: str, proc: DocumentProcessor, vs: VectorStoreManager):
    dir_path = Path(dir_str)
    if not dir_path.is_dir():
        print(f"[ERROR] Directory not found: {dir_str}")
        return

    supported = DocumentProcessor.SUPPORTED_EXTENSIONS
    files = [f for f in dir_path.glob("*.*") if f.suffix.lower() in supported]

    if not files:
        print(f"[WARNING] No supported files ({', '.join(sorted(supported))}) found in: {dir_str}")
        return

    print(f"\nIngesting {len(files)} documents from '{dir_path}'...")
    all_docs = []
    for f in sorted(files):
        try:
            docs = proc.process_file(str(f))
            print(f"   - {f.name} -> {len(docs)} chunks")
            all_docs.extend(docs)
        except Exception as e:
            print(f"   [WARNING] Failed to process {f.name}: {e}")

    if all_docs:
        print(f"\nEmbedding {len(all_docs)} total chunks into vector store...")
        added = vs.add_documents(all_docs)
        print(f"[SUCCESS] Successfully added {added} chunks to knowledge collection.")
    else:
        print("[ERROR] No chunks could be created.")


def main():
    print_banner()
    parser = argparse.ArgumentParser(description="Admin Ingestion CLI for Enterprise RAG")
    parser.add_argument("--file", "-f", help="Ingest a specific file (PDF, HTML, MD, TXT)")
    parser.add_argument("--dir", "-d", help="Ingest all supported documents from a directory")
    parser.add_argument("--stats", "-s", action="store_true", help="Display collection statistics")
    parser.add_argument("--clear", "-c", action="store_true", help="Clear the vector index")

    args = parser.parse_args()

    vs = VectorStoreManager()
    proc = DocumentProcessor()

    if args.clear:
        cmd_clear(vs)
    elif args.file:
        cmd_ingest_file(args.file, proc, vs)
    elif args.dir:
        cmd_ingest_dir(args.dir, proc, vs)
    elif args.stats:
        cmd_stats(vs)
    else:
        cmd_stats(vs)
        print("Usage examples:")
        print("   python admin_ingest.py --dir ./sample_docs")
        print("   python admin_ingest.py --file path/to/policy.pdf")
        print("   python admin_ingest.py --stats")
        print("   python admin_ingest.py --clear")


if __name__ == "__main__":
    main()
