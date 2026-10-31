import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.vectorstore import VectorStoreManager
from app.retriever import Retriever
from app.generator import AnswerGenerator
from app.evaluator import Evaluator

def main():
    vs = VectorStoreManager()
    retriever = Retriever(vector_store=vs)
    generator = AnswerGenerator()
    evaluator = Evaluator(retriever=retriever, generator=generator)

    test_path = Path(__file__).resolve().parent / "test_questions.json"
    test_set = evaluator.load_test_set(str(test_path))
    report = evaluator.evaluate(test_set)

    print("=" * 65)
    print("EVALUATION REPORT BENCHMARK RESULTS")
    print("=" * 65)
    print(f"Number of Questions Evaluated: {report['num_questions']}")
    print(f"Average Precision@K:          {report['precision_at_k'] * 100:.1f}%")
    print(f"Average Recall@K:             {report['recall_at_k'] * 100:.1f}%")
    print(f"Mean Reciprocal Rank (MRR):    {report['mrr']:.3f}")
    print(f"Overall Accuracy:             {report['accuracy'] * 100:.1f}%")
    print(f"Average Groundedness Score:   {report['groundedness'] * 100:.1f}%")
    print("=" * 65)
    for i, r in enumerate(report["results"], 1):
        status = "PASS" if r["passed"] else "FAIL"
        q_type = r["type"].upper()
        print(f"[{status}] Q{i:02d} [{q_type:12s}] {r['question'][:45]}... -> Score: {r['score']}")

if __name__ == "__main__":
    main()
