"""Shared fixtures. No test here calls Groq or loads the embedding model."""

import pytest
from llama_index.core.llms import MockLLM

import src.agents.ticket_agent as ticket_agent
import src.agents.coordinator_agent as coordinator_agent


@pytest.fixture
def tickets_file(tmp_path, monkeypatch):
    """Point the ticket storage at a temporary file."""
    path = tmp_path / "tickets.json"
    monkeypatch.setattr(ticket_agent, "TICKETS_FILE", path)
    return path


@pytest.fixture
def draft():
    """The module-level ticket draft, reset before and after each test."""
    coordinator_agent.ticket_draft.reset()
    coordinator_agent.ticket_draft.turn = 0
    coordinator_agent.ticket_draft.last_message = ""
    yield coordinator_agent.ticket_draft
    coordinator_agent.ticket_draft.reset()


@pytest.fixture
def tools(draft, tickets_file):
    """The Coordinator's tool functions by name (built with a fake LLM)."""
    agent = coordinator_agent.create_coordinator_agent(
        query_engine=None, llm=MockLLM()
    )
    return {tool.metadata.name: tool.fn for tool in agent.tools}


@pytest.fixture
def say():
    """Simulate the employee sending a message (what main.py does)."""
    return coordinator_agent.begin_user_turn
