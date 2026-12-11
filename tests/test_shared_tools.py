"""Unit tests for the shared tool functions in src/tools/.

These test the functions directly, with no agent involved. The agents'
exact outputs are pinned separately in test_golden_tool_outputs.py.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import config
import src.agents.ticket_agent as ticket_agent
from src.tools.knowledge import (
    NO_RELEVANT_DOCUMENTATION,
    find_relevant_nodes,
    format_documents,
    search_knowledge_documents,
)
from src.tools.tickets import format_ticket_status, get_ticket_status_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

class FakeNode:
    def __init__(self, score, text="text"):
        self.score = score
        self._text = text

    def get_content(self):
        return self._text


def engine_returning(*nodes):
    """A query engine with only a retriever. It has NO query() method, so any
    attempt to generate an answer would raise AttributeError."""
    calls = []

    def retrieve(question):
        calls.append(question)
        return list(nodes)

    return SimpleNamespace(retriever=SimpleNamespace(retrieve=retrieve), calls=calls)


def scores_to_nodes(scores):
    return [FakeNode(score, f"chunk {i}") for i, score in enumerate(scores)]


# ---------------------------------------------------------------------------
# find_relevant_nodes
# ---------------------------------------------------------------------------

def test_find_relevant_nodes_applies_the_threshold_rule():
    t = config.SIMILARITY_THRESHOLD
    below = FakeNode(t - 0.001, "below")
    at = FakeNode(t, "at")
    above = FakeNode(t + 0.2, "above")
    unscored = FakeNode(None, "unscored")
    engine = engine_returning(below, at, unscored, above)

    retrieved, relevant = find_relevant_nodes(engine, "q")

    assert retrieved == [below, at, unscored, above]      # everything, untouched
    assert relevant == [at, above]                        # kept ones, retrieval order


def test_find_relevant_nodes_retrieves_once_with_the_question():
    engine = engine_returning(FakeNode(1.0))

    find_relevant_nodes(engine, "my printer is offline")

    assert engine.calls == ["my printer is offline"]


def test_find_relevant_nodes_with_no_results():
    assert find_relevant_nodes(engine_returning(), "q") == ([], [])


def test_find_relevant_nodes_reads_the_threshold_at_call_time(monkeypatch):
    node = FakeNode(0.40)
    engine = engine_returning(node)

    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.50)
    assert find_relevant_nodes(engine, "q")[1] == []

    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.30)
    assert find_relevant_nodes(engine, "q")[1] == [node]


# The two agents used to apply the rule in different ways. These tests keep
# a copy of each ORIGINAL formulation and check the shared rule agrees with it.

def original_knowledge_agent_accepts(scores):
    """The Knowledge Agent's old gate: best score must reach the threshold."""
    real_scores = [s for s in scores if s is not None]
    return bool(real_scores) and max(real_scores) >= config.SIMILARITY_THRESHOLD


def original_coordinator_documents(scores):
    """The Coordinator's old filter-and-format loop."""
    relevant = [
        node for node in scores_to_nodes(scores)
        if node.score is not None and node.score >= config.SIMILARITY_THRESHOLD
    ]
    if not relevant:
        return (
            "NO_RELEVANT_INFORMATION: "
            "No sufficiently relevant documentation was found."
        )
    results = []
    for i, node in enumerate(relevant, start=1):
        results.append(f"Document {i}:\n{node.get_content()}")
    return "\n\n".join(results)


T = config.SIMILARITY_THRESHOLD
SCORE_CASES = [
    [],
    [None],
    [None, None],
    [0.0],
    [T - 0.001],
    [T],
    [T + 0.001],
    [1.0],
    [T - 0.1, T + 0.1],
    [T + 0.1, T - 0.1],
    [None, T - 0.1],
    [None, T],
    [T, T, T],
    [T - 0.1, None, T + 0.3, T - 0.001, T + 0.05],
    [-0.5, 0.0, T],
]


@pytest.mark.parametrize("scores", SCORE_CASES, ids=[str(c) for c in SCORE_CASES])
def test_shared_rule_matches_the_original_knowledge_agent_gate(scores):
    _, relevant = find_relevant_nodes(engine_returning(*scores_to_nodes(scores)), "q")

    assert bool(relevant) == original_knowledge_agent_accepts(scores)


@pytest.mark.parametrize("scores", SCORE_CASES, ids=[str(c) for c in SCORE_CASES])
def test_shared_search_matches_the_original_coordinator_output(scores):
    engine = engine_returning(*scores_to_nodes(scores))

    assert search_knowledge_documents(engine, "q") == original_coordinator_documents(scores)


# ---------------------------------------------------------------------------
# format_documents and search_knowledge_documents
# ---------------------------------------------------------------------------

def test_format_documents_exact_text():
    assert format_documents([]) == ""
    assert format_documents([FakeNode(1, "One")]) == "Document 1:\nOne"
    assert (
        format_documents([FakeNode(1, "One"), FakeNode(1, "Two")])
        == "Document 1:\nOne\n\nDocument 2:\nTwo"
    )


def test_search_returns_the_marker_text_when_nothing_is_relevant():
    engine = engine_returning(FakeNode(T - 0.1))

    result = search_knowledge_documents(engine, "q")

    assert result == (
        "NO_RELEVANT_INFORMATION: No sufficiently relevant documentation was found."
    )
    assert result == NO_RELEVANT_DOCUMENTATION


def test_search_returns_only_relevant_documents_and_never_generates():
    engine = engine_returning(
        FakeNode(T + 0.1, "Keep me"),
        FakeNode(T - 0.1, "Drop me"),
    )

    # engine has no query() method: calling it would raise AttributeError.
    assert search_knowledge_documents(engine, "q") == "Document 1:\nKeep me"
    assert engine.calls == ["q"]


# ---------------------------------------------------------------------------
# Ticket status
# ---------------------------------------------------------------------------

STORED_TICKET = {
    "ticket_id": "IT-ABCD1234",
    "employee_id": "EMP100",
    "issue_description": "Printer on floor 2 is jammed",
    "category": "Hardware",
    "priority": "Low",
    "status": "Open",
    "created_at": "2026-01-01T00:00:00+00:00",     # stored, but not shown
}

STATUS_TEXT = (
    "Ticket ID: IT-ABCD1234\n"
    "Employee ID: EMP100\n"
    "Issue: Printer on floor 2 is jammed\n"
    "Category: Hardware\n"
    "Priority: Low\n"
    "Status: Open"
)


def test_format_ticket_status_exact_text():
    assert format_ticket_status(STORED_TICKET) == STATUS_TEXT


@pytest.fixture
def stored_ticket(tickets_file):
    return ticket_agent.create_ticket(
        "EMP100", "Printer on floor 2 is jammed", "Hardware", "Low"
    )


def test_get_ticket_status_text_for_a_stored_ticket(stored_ticket):
    ticket_id = stored_ticket["ticket_id"]

    assert get_ticket_status_text(ticket_id) == STATUS_TEXT.replace("IT-ABCD1234", ticket_id)


def test_get_ticket_status_text_ignores_spaces_and_letter_case(stored_ticket):
    ticket_id = stored_ticket["ticket_id"]
    expected = get_ticket_status_text(ticket_id)

    assert get_ticket_status_text(f"  {ticket_id} ") == expected
    assert get_ticket_status_text(ticket_id.lower()) == expected


def test_get_ticket_status_text_not_found(stored_ticket):
    assert get_ticket_status_text("IT-00000000") == "No ticket was found with ID IT-00000000."


def test_not_found_message_repeats_the_id_exactly_as_given(stored_ticket):
    assert get_ticket_status_text("  it-00000000 ") == "No ticket was found with ID   it-00000000 ."


def test_get_ticket_status_text_with_no_tickets_file(tickets_file):
    assert not tickets_file.exists()

    assert get_ticket_status_text("IT-00000000") == "No ticket was found with ID IT-00000000."


# ---------------------------------------------------------------------------
# The shared modules stay framework-independent
# ---------------------------------------------------------------------------

def test_shared_modules_do_not_import_llamaindex():
    """A future MCP server must be able to import these without LlamaIndex."""
    code = (
        "import sys\n"
        "import src.tools.knowledge, src.tools.tickets\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'llama_index')\n"
        "print(loaded)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
    )

    assert result.stdout.strip() == "[]"
