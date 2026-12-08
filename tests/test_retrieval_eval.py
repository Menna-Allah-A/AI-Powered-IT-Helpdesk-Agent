"""Tests the evaluation logic itself with a fake retriever (no embeddings)."""

from evaluation.retrieval_eval import evaluate

CASES = {
    "in_scope": [
        {"question": "wifi down", "expected": ["wifi.txt"]},
        {"question": "printer jam", "expected": ["printer.txt"]},
        {"question": "slow pc", "expected": ["slow.txt"]},
    ],
    "out_of_scope": [{"question": "capital of France"}],
}

FAKE_RESULTS = {
    "wifi down": [("wifi.txt", 0.60), ("other.txt", 0.30)],        # rank 1
    "printer jam": [("other.txt", 0.40), ("printer.txt", 0.28)],   # rank 2, weak score
    "slow pc": [("other.txt", 0.30), ("more.txt", 0.20)],          # miss
    "capital of France": [("other.txt", 0.12)],
}


def retrieve(question):
    return FAKE_RESULTS[question]


def test_hit_rates():
    result = evaluate(retrieve, CASES, thresholds=[0.2, 0.5])

    assert result["hit_at_1"] == 1 / 3
    assert result["hit_at_k"] == 2 / 3
    assert [r["rank"] for r in result["in_scope"]] == [1, 2, None]


def test_threshold_sweep():
    low, high = evaluate(retrieve, CASES, thresholds=[0.2, 0.5])["sweep"]

    assert low["in_scope_answered_correctly"] == 2 / 3   # wifi and printer pass 0.2
    assert high["in_scope_answered_correctly"] == 1 / 3  # only wifi passes 0.5
    assert low["out_of_scope_wrongly_answered"] == 0     # 0.12 stays below 0.2
