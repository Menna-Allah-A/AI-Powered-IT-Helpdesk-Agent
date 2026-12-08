"""Retrieval evaluation: no Groq calls, only the embedding model + ChromaDB.

Run from the project root:   python -m evaluation.retrieval_eval

For every labeled question it checks whether an expected document is in the
top-k retrieved chunks, and sweeps the similarity threshold to show how many
in-scope questions get answered vs how many out-of-scope questions wrongly do.
"""

import json
from pathlib import Path

CASES_FILE = Path(__file__).with_name("retrieval_cases.json")
THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def evaluate(retrieve, cases, thresholds=THRESHOLDS, k=3):
    """retrieve(question) -> list of (file_name, score), best first."""

    in_scope = []
    for case in cases["in_scope"]:
        hits = retrieve(case["question"])[:k]
        expected = set(case["expected"])
        rank = next(
            (i + 1 for i, (name, _) in enumerate(hits) if name in expected),
            None,
        )
        in_scope.append({
            "question": case["question"],
            "expected": case["expected"],
            "rank": rank,
            "best_score": max((s for _, s in hits), default=0.0),
            "top": hits,
        })

    out_scope = []
    for case in cases["out_of_scope"]:
        hits = retrieve(case["question"])[:k]
        out_scope.append({
            "question": case["question"],
            "best_score": max((s for _, s in hits), default=0.0),
            "top": hits,
        })

    n_in = len(in_scope)
    n_out = len(out_scope)

    sweep = []
    for t in thresholds:
        answered = [
            r for r in in_scope
            if any(
                score >= t and name in set(r["expected"])
                for name, score in r["top"]
            )
        ]
        wrongly = [r for r in out_scope if r["best_score"] >= t]
        sweep.append({
            "threshold": t,
            "in_scope_answered_correctly": len(answered) / n_in if n_in else 0,
            "out_of_scope_wrongly_answered": len(wrongly) / n_out if n_out else 0,
        })

    return {
        "n_in_scope": n_in,
        "n_out_of_scope": n_out,
        "hit_at_1": sum(1 for r in in_scope if r["rank"] == 1) / n_in if n_in else 0,
        "hit_at_k": sum(1 for r in in_scope if r["rank"] is not None) / n_in if n_in else 0,
        "k": k,
        "sweep": sweep,
        "in_scope": in_scope,
        "out_of_scope": out_scope,
    }


def print_report(result):
    print(f"\nIn-scope questions: {result['n_in_scope']}   "
          f"Out-of-scope questions: {result['n_out_of_scope']}")
    print(f"hit@1 = {result['hit_at_1']:.0%}    hit@{result['k']} = {result['hit_at_k']:.0%}")

    print("\nThreshold sweep (a chunk score must be >= threshold):")
    print("  threshold | in-scope answered correctly | out-of-scope wrongly answered")
    for row in result["sweep"]:
        print(f"    {row['threshold']:.2f}    |"
              f"          {row['in_scope_answered_correctly']:>5.0%}"
              f"             |            {row['out_of_scope_wrongly_answered']:>5.0%}")

    print("\nIn-scope questions where the expected document is NOT in the top results:")
    misses = [r for r in result["in_scope"] if r["rank"] is None]
    if not misses:
        print("  none")
    for r in misses:
        print(f"  - {r['question']}")
        print(f"      expected: {', '.join(r['expected'])}")
        print(f"      got:      {', '.join(f'{n} ({s:.2f})' for n, s in r['top'])}")

    print("\nBest score per out-of-scope question (these should stay LOW):")
    for r in result["out_of_scope"]:
        print(f"  {r['best_score']:.2f}  {r['question']}")


def main():
    from dotenv import load_dotenv
    from llama_index.core import Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from src.ingestion.vector_store import load_vector_index, get_collection_count

    load_dotenv()
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Vectors in ChromaDB:", get_collection_count())
    retriever = load_vector_index().as_retriever(similarity_top_k=3)

    def retrieve(question):
        return [
            (node.metadata.get("file_name"), node.score or 0.0)
            for node in retriever.retrieve(question)
        ]

    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    print_report(evaluate(retrieve, cases))


if __name__ == "__main__":
    main()
