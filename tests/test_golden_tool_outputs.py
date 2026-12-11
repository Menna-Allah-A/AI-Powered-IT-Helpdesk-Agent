"""Golden tests: the exact CURRENT behaviour of the two tools that are about
to be extracted into src/tools/ (knowledge search and ticket status).

Every expected value below is a literal copied from the implementation as it
is today (commit 39b5fc3), not computed from the code under test. These tests
were written and run BEFORE the refactoring, so after the refactoring they
answer one question: did anything the agents or the model can observe change?

Pinned here: tool names, descriptions, argument schemas, function signatures,
exact output text, which nodes pass the threshold, and how often retrieval
and generation are called.
"""

import inspect
from types import SimpleNamespace

import pytest
from llama_index.core.llms import MockLLM

from src import config
import src.agents.ticket_agent as ticket_agent
from src.agents.coordinator_agent import create_coordinator_agent
from src.agents.knowledge_agent import create_knowledge_agent


# ---------------------------------------------------------------------------
# Expected values (literals captured from the current implementation)
# ---------------------------------------------------------------------------

COORDINATOR_NO_INFO = (
    "NO_RELEVANT_INFORMATION: No sufficiently relevant documentation was found."
)

KNOWLEDGE_NO_INFO_EMPTY = (
    "NO_RELEVANT_INFORMATION: The knowledge base does not contain information "
    "relevant to this question. Tell the employee that the issue needs IT support."
)

KNOWLEDGE_NO_INFO_WEAK = (
    "NO_RELEVANT_INFORMATION: The retrieved documents are not sufficiently "
    "relevant to this question. Tell the employee that the issue needs IT support."
)

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"title": "Question", "type": "string"}},
    "required": ["question"],
}

TICKET_ID_SCHEMA = {
    "type": "object",
    "properties": {"ticket_id": {"title": "Ticket Id", "type": "string"}},
    "required": ["ticket_id"],
}

# (agent, tool name, description, parameter schema, parameter name)
GOLDEN_TOOLS = [
    (
        "coordinator",
        "search_knowledge_base",
        "Search the internal IT knowledge base for documented troubleshooting "
        "instructions and technical guidance.",
        QUESTION_SCHEMA,
        "question",
    ),
    (
        "coordinator",
        "check_ticket_status",
        "Use this tool when an employee asks about an existing support ticket. "
        "The employee must provide the ticket ID.",
        TICKET_ID_SCHEMA,
        "ticket_id",
    ),
    (
        "knowledge",
        "search_knowledge_base",
        "Search the IT knowledge base for troubleshooting information. "
        "Use this tool to answer employee IT questions.",
        QUESTION_SCHEMA,
        "question",
    ),
]


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

class FakeNode:
    def __init__(self, score, text):
        self.score = score
        self._text = text

    def get_content(self):
        return self._text


class Answer:
    """Like LlamaIndex's Response: only str() gives the answer text."""

    def __init__(self, text):
        self._text = text

    def __str__(self):
        return self._text


class FakeQueryEngine:
    """Returns fixed nodes and records every call made to it."""

    def __init__(self, *nodes, answer="synthesized answer"):
        self._nodes = list(nodes)
        self._answer = answer
        self.retrieve_calls = []
        self.query_calls = []
        self.retriever = SimpleNamespace(retrieve=self._retrieve)

    def _retrieve(self, question):
        self.retrieve_calls.append(question)
        return list(self._nodes)

    def query(self, question):
        self.query_calls.append(question)
        return Answer(self._answer)


def get_tool(agent_type, tool_name, engine=None):
    engine = engine or FakeQueryEngine()
    if agent_type == "coordinator":
        agent = create_coordinator_agent(engine, MockLLM())
    else:
        agent = create_knowledge_agent(engine, MockLLM())
    return next(t for t in agent.tools if t.metadata.name == tool_name)


def coordinator_search(engine):
    return get_tool("coordinator", "search_knowledge_base", engine).fn


def knowledge_search(engine):
    return get_tool("knowledge", "search_knowledge_base", engine).fn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def test_threshold_value_is_unchanged():
    # If you retune the threshold on purpose, update this one line.
    assert config.SIMILARITY_THRESHOLD == 0.25


# ---------------------------------------------------------------------------
# Tool names, descriptions, argument schemas and signatures
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "agent_type, name, description, schema, param",
    GOLDEN_TOOLS,
    ids=[f"{t[0]}:{t[1]}" for t in GOLDEN_TOOLS],
)
def test_tool_metadata_is_unchanged(agent_type, name, description, schema, param):
    tool = get_tool(agent_type, name)

    assert tool.metadata.name == name
    assert tool.metadata.description == description
    assert tool.metadata.get_parameters_dict() == schema
    assert tool.metadata.return_direct is False


@pytest.mark.parametrize(
    "agent_type, name, description, schema, param",
    GOLDEN_TOOLS,
    ids=[f"{t[0]}:{t[1]}" for t in GOLDEN_TOOLS],
)
def test_tool_function_signature_is_unchanged(agent_type, name, description, schema, param):
    signature = inspect.signature(get_tool(agent_type, name).fn)

    assert list(signature.parameters) == [param]
    assert signature.parameters[param].annotation is str
    assert signature.return_annotation is str


# ---------------------------------------------------------------------------
# Coordinator knowledge search (returns the relevant document text itself)
# ---------------------------------------------------------------------------

def test_coordinator_search_returns_relevant_documents_in_retrieval_order():
    engine = FakeQueryEngine(
        FakeNode(config.SIMILARITY_THRESHOLD + 0.30, "Alpha text"),
        FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Weak text"),    # filtered out
        FakeNode(None, "Unscored text"),                              # filtered out
        FakeNode(config.SIMILARITY_THRESHOLD + 0.05, "Beta text"),
    )

    result = coordinator_search(engine)("my wifi is down")

    # Numbered 1, 2 over the kept nodes only, in retrieval order (not sorted by score).
    assert result == "Document 1:\nAlpha text\n\nDocument 2:\nBeta text"
    assert type(result) is str


def test_coordinator_search_keeps_a_node_exactly_at_the_threshold():
    engine = FakeQueryEngine(FakeNode(config.SIMILARITY_THRESHOLD, "Edge text"))

    assert coordinator_search(engine)("q") == "Document 1:\nEdge text"


def test_coordinator_search_drops_a_node_just_below_the_threshold():
    engine = FakeQueryEngine(FakeNode(config.SIMILARITY_THRESHOLD - 0.001, "Almost"))

    assert coordinator_search(engine)("q") == COORDINATOR_NO_INFO


@pytest.mark.parametrize(
    "nodes",
    [
        [],
        [FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Weak")],
        [FakeNode(None, "Unscored")],
    ],
    ids=["no results", "all below threshold", "only unscored"],
)
def test_coordinator_search_with_nothing_relevant_returns_the_marker(nodes):
    engine = FakeQueryEngine(*nodes)

    assert coordinator_search(engine)("q") == COORDINATOR_NO_INFO


def test_coordinator_search_retrieves_once_and_never_generates():
    engine = FakeQueryEngine(FakeNode(config.SIMILARITY_THRESHOLD + 0.10, "Text"))

    coordinator_search(engine)("restart my router")

    assert engine.retrieve_calls == ["restart my router"]
    assert engine.query_calls == []


# ---------------------------------------------------------------------------
# Knowledge Agent knowledge search (gates on the best score, then generates)
# ---------------------------------------------------------------------------

def test_knowledge_search_with_no_results_returns_the_empty_message():
    engine = FakeQueryEngine()

    assert knowledge_search(engine)("q") == KNOWLEDGE_NO_INFO_EMPTY
    assert engine.query_calls == []


@pytest.mark.parametrize(
    "nodes",
    [
        [FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Weak")],
        [FakeNode(config.SIMILARITY_THRESHOLD - 0.001, "Almost")],
        [FakeNode(None, "Unscored")],
    ],
    ids=["below threshold", "just below threshold", "only unscored"],
)
def test_knowledge_search_with_nothing_relevant_returns_the_weak_message(nodes):
    engine = FakeQueryEngine(*nodes)

    assert knowledge_search(engine)("q") == KNOWLEDGE_NO_INFO_WEAK
    assert engine.query_calls == []


def test_knowledge_search_returns_the_generated_answer_as_a_string():
    engine = FakeQueryEngine(
        FakeNode(config.SIMILARITY_THRESHOLD + 0.10, "Strong"),
        answer="Restart the router, then wait one minute.",
    )

    result = knowledge_search(engine)("my wifi is down")

    assert result == "Restart the router, then wait one minute."
    assert type(result) is str                       # str() was applied to the response
    assert engine.retrieve_calls == ["my wifi is down"]
    assert engine.query_calls == ["my wifi is down"]


def test_knowledge_search_generates_when_the_best_node_is_exactly_at_the_threshold():
    engine = FakeQueryEngine(FakeNode(config.SIMILARITY_THRESHOLD, "Edge"))

    assert knowledge_search(engine)("q") == "synthesized answer"


def test_knowledge_search_generates_even_if_other_nodes_are_weak():
    # The gate looks at the BEST score only; weak nodes are not filtered out here.
    engine = FakeQueryEngine(
        FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Weak"),
        FakeNode(config.SIMILARITY_THRESHOLD + 0.10, "Strong"),
        FakeNode(None, "Unscored"),
    )

    assert knowledge_search(engine)("q") == "synthesized answer"
    assert engine.query_calls == ["q"]


# ---------------------------------------------------------------------------
# Coordinator ticket status
# ---------------------------------------------------------------------------

@pytest.fixture
def stored_ticket(tickets_file):
    return ticket_agent.create_ticket(
        "EMP100", "Printer on floor 2 is jammed", "Hardware", "Low"
    )


def expected_status_text(ticket_id):
    return (
        f"Ticket ID: {ticket_id}\n"
        "Employee ID: EMP100\n"
        "Issue: Printer on floor 2 is jammed\n"
        "Category: Hardware\n"
        "Priority: Low\n"
        "Status: Open"
    )


def check_status(ticket_id):
    return get_tool("coordinator", "check_ticket_status").fn(ticket_id)


def test_ticket_status_found_has_the_exact_format(stored_ticket):
    result = check_status(stored_ticket["ticket_id"])

    assert result == expected_status_text(stored_ticket["ticket_id"])
    assert type(result) is str


def test_ticket_status_lookup_ignores_surrounding_spaces_and_letter_case(stored_ticket):
    ticket_id = stored_ticket["ticket_id"]

    assert check_status(f"  {ticket_id}  ") == expected_status_text(ticket_id)
    assert check_status(ticket_id.lower()) == expected_status_text(ticket_id)


def test_ticket_status_not_found_message(stored_ticket):
    assert check_status("IT-00000000") == "No ticket was found with ID IT-00000000."


def test_ticket_status_not_found_repeats_the_id_exactly_as_given(stored_ticket):
    # The lookup strips spaces, but the message quotes the id as the model passed it.
    assert check_status("  it-00000000 ") == "No ticket was found with ID   it-00000000 ."
