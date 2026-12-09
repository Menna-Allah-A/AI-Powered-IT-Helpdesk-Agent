from types import SimpleNamespace

import pytest
from llama_index.core.llms import MockLLM

from src import config
from src.agents.coordinator_agent import create_coordinator_agent
from src.agents.knowledge_agent import create_knowledge_agent


class FakeNode:
    def __init__(self, score, text="Restart the router."):
        self.score = score
        self._text = text

    def get_content(self):
        return self._text


def fake_query_engine(score):
    return SimpleNamespace(
        retriever=SimpleNamespace(
            retrieve=lambda question: [FakeNode(score)]
        ),
        query=lambda question: "generated answer",
    )


def get_search_tool(agent):
    return next(
        tool.fn
        for tool in agent.tools
        if tool.metadata.name == "search_knowledge_base"
    )


def build_search_function(agent_type, score):
    engine = fake_query_engine(score)

    if agent_type == "coordinator":
        agent = create_coordinator_agent(engine, MockLLM())
    else:
        agent = create_knowledge_agent(engine, MockLLM())

    return get_search_tool(agent)


@pytest.mark.parametrize("agent_type", ["coordinator", "knowledge"])
def test_score_below_threshold_is_rejected(agent_type, monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.35)

    search = build_search_function(agent_type, 0.30)

    result = search("My Wi-Fi is not working")

    assert result.startswith("NO_RELEVANT_INFORMATION")


@pytest.mark.parametrize("agent_type", ["coordinator", "knowledge"])
def test_score_at_threshold_is_accepted(agent_type, monkeypatch):
    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.35)

    search = build_search_function(agent_type, 0.35)

    result = search("My Wi-Fi is not working")

    assert not result.startswith("NO_RELEVANT_INFORMATION")


@pytest.mark.parametrize("agent_type", ["coordinator", "knowledge"])
def test_changing_config_changes_agent_behavior(agent_type, monkeypatch):
    search = build_search_function(agent_type, 0.30)

    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.35)
    result_before = search("My Wi-Fi is not working")

    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.25)
    result_after = search("My Wi-Fi is not working")

    assert result_before.startswith("NO_RELEVANT_INFORMATION")
    assert not result_after.startswith("NO_RELEVANT_INFORMATION")