"""Checks the logger against REAL agents driven by a scripted fake LLM
(no Groq calls)."""

import asyncio
import json

import pytest
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool

from src.observability import run_agent_logged, setup_logging


def scripted_llm(*steps):
    """steps: ("tool", name, kwargs) or ("text", reply), used in order."""
    remaining = iter(steps)

    def generate(messages, **kwargs):
        step = next(remaining)
        if step[0] == "tool":
            block = ToolCallBlock(
                tool_name=step[1], tool_kwargs=step[2], tool_call_id=f"call-{step[1]}"
            )
            return ChatMessage(role=MessageRole.ASSISTANT, blocks=[block])
        return ChatMessage(role=MessageRole.ASSISTANT, content=step[1])

    return MockFunctionCallingLLM(response_generator=generate)


def echo(text: str) -> str:
    """Echo the text back."""
    return f"echo:{text}"


@pytest.fixture
def log_lines(tmp_path):
    log_file = tmp_path / "events.jsonl"
    setup_logging(log_file)

    def read():
        return [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]

    return read


def test_single_agent_with_one_tool_call(log_lines):
    agent = FunctionAgent(
        name="Solo",
        description="test agent",
        tools=[FunctionTool.from_defaults(echo)],
        llm=scripted_llm(("tool", "echo", {"text": "hi"}), ("text", "done")),
    )

    response = asyncio.run(run_agent_logged(agent, "hello", label="test"))

    assert str(response) == "done"
    (event,) = log_lines()
    assert event["label"] == "test"
    assert event["message"] == "hello"
    assert event["agent_path"] == ["Solo"]
    assert event["handoffs"] == 0
    assert event["tool_calls"] == ["echo"]
    assert event["llm_steps"] == 2          # tool request + final answer
    assert event["status"] == "ok"
    assert event["error"] is None
    assert event["latency_s"] >= 0


def test_handoff_between_two_agents_is_counted(log_lines):
    first = FunctionAgent(
        name="Troubleshooting", description="first", tools=[], can_handoff_to=["Ticket"],
        llm=scripted_llm(("tool", "handoff", {"to_agent": "Ticket", "reason": "wants a ticket"})),
    )
    second = FunctionAgent(
        name="Ticket", description="second", tools=[], can_handoff_to=["Troubleshooting"],
        llm=scripted_llm(("text", "Which employee ID?")),
    )
    swarm = AgentWorkflow(agents=[first, second], root_agent="Troubleshooting")

    response = asyncio.run(run_agent_logged(swarm, "I want a ticket", label="swarm"))

    assert str(response) == "Which employee ID?"
    (event,) = log_lines()
    assert event["agent_path"] == ["Troubleshooting", "Ticket"]
    assert event["handoffs"] == 1
    assert event["tool_calls"] == ["handoff"]
    assert event["llm_steps"] == 2
    assert event["status"] == "ok"


def test_errors_are_logged_and_re_raised(log_lines):
    def explode(messages, **kwargs):
        raise RuntimeError("model unavailable")

    agent = FunctionAgent(
        name="Solo", description="test agent", tools=[],
        llm=MockFunctionCallingLLM(response_generator=explode),
    )

    with pytest.raises(Exception):
        asyncio.run(run_agent_logged(agent, "hello", label="test"))

    (event,) = log_lines()
    assert event["status"] == "error"
    assert event["error"] is not None
    assert "model unavailable" in event["error"]
