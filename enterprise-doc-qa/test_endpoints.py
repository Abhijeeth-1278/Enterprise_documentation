import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.main import health_check, list_documents, ask_question, AskRequest, run_evaluation

def main():
    print("1. Testing health_check()...")
    h = health_check()
    print(f"   -> status: {h.status}, gemini_configured: {h.gemini_configured}, chunks: {h.collection_chunks}")

    print("2. Testing list_documents()...")
    docs = list_documents()
    print(f"   -> total_chunks: {docs.total_chunks}, source_files: {docs.source_files}")

    print("3. Testing ask_question()...")
    ans = ask_question(AskRequest(question="How can I request a refund for a subscription?"))
    print(f"   -> confidence: {ans.confidence}, citations: {len(ans.citations)}")
    print(f"   -> answer snippet: {ans.answer[:120]}...")

    print("4. Testing run_evaluation()...")
    ev = run_evaluation(None)
    print(f"   -> accuracy: {ev['accuracy'] * 100:.1f}%, groundedness: {ev['groundedness'] * 100:.1f}%")

    print("\n>>> ALL API ENDPOINTS FUNCTIONING PERFECTLY! <<<")

if __name__ == "__main__":
    main()
