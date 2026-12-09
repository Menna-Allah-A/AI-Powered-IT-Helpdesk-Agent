"""End-to-end characterization tests for the Coordinator Agent.

These drive the REAL Coordinator (real FunctionAgent, real tools, real ticket
safeguards) with a scripted fake LLM, so no Groq calls are made. The script
says what the "model" does on each employee message; the code then decides
what actually happens. The tests pin down today's behaviour so that later
refactoring cannot change it unnoticed.

What they prove: the wiring (tool names, tool results, safeguards, the
main.py glue around the agent). What they do NOT prove: that the real model
follows the system prompt. Only a real run can show that.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.memory import Memory

from src import config
import src.agents.ticket_agent as ticket_agent
from src.agents.coordinator_agent import (
    begin_user_turn,
    create_coordinator_agent,
    ensure_summary_shown,
)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def tool(name, **kwargs):
    """Script step: the model asks to call a tool."""
    return ("tool", name, kwargs)


def text(reply):
    """Script step: the model writes a reply (this ends the turn)."""
    return ("text", reply)


def scripted_llm(*steps):
    """A fake LLM that plays the steps in order, across the whole conversation.

    Returns (llm, remaining). `remaining` is the list of steps not used yet:
    a test asserts it is empty at the end, which proves the agent asked the
    model exactly as many times as the script expected.
    """
    remaining = list(steps)

    def generate(messages, **kwargs):
        step = remaining.pop(0)
        if step[0] == "tool":
            block = ToolCallBlock(
                tool_name=step[1], tool_kwargs=step[2], tool_call_id=f"call-{len(remaining)}"
            )
            return ChatMessage(role=MessageRole.ASSISTANT, blocks=[block])
        return ChatMessage(role=MessageRole.ASSISTANT, content=step[1])

    return MockFunctionCallingLLM(response_generator=generate), remaining


class FakeNode:
    def __init__(self, score, text):
        self.score = score
        self._text = text

    def get_content(self):
        return self._text


def fake_query_engine(*nodes):
    """Stands in for the ChromaDB query engine; only .retriever is used."""
    return SimpleNamespace(retriever=SimpleNamespace(retrieve=lambda question: list(nodes)))


class Conversation:
    """Plays an employee conversation the way main.py does:
    begin_user_turn -> agent.run (with memory) -> ensure_summary_shown."""

    def __init__(self, steps, query_engine=None):
        llm, self.remaining = scripted_llm(*steps)
        self.agent = create_coordinator_agent(query_engine, llm)
        self.memory = Memory.from_defaults(session_id="test", token_limit=40000)
        self.tool_results = []  # (tool_name, output) in the order they ran

    def say(self, message):
        """Send one employee message; return the reply the employee would see."""
        begin_user_turn(message)
        return asyncio.run(self._run(message))

    async def _run(self, message):
        handler = self.agent.run(user_msg=message, memory=self.memory)
        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                self.tool_results.append((event.tool_name, str(event.tool_output.content)))
        return ensure_summary_shown(str(await handler))

    def tools_run(self):
        return [name for name, _ in self.tool_results]

    def last_output(self, tool_name):
        return next(out for name, out in reversed(self.tool_results) if name == tool_name)


def stored_tickets(tickets_file):
    return json.loads(tickets_file.read_text(encoding="utf-8")) if tickets_file.exists() else []


def collect_all_fields():
    """Script for the first three employee messages of a normal ticket flow
    (employee ID, issue, category - one field per message). It ends with the
    model asking for the priority, which each test then sends itself."""
    return [
        tool("save_ticket_field", field_name="employee_id", value="EMP622"),
        text("Thanks. What is the issue?"),
        tool("save_ticket_field", field_name="issue_description", value="My laptop keeps shutting down"),
        text("Which category: Hardware, Software, Network, Access or Other?"),
        tool("save_ticket_field", field_name="category", value="Hardware"),
        text("How urgent is it: Low, Medium, High or Critical?"),
    ]


def reach_summary(conv):
    """Employee sends the first three fields (ID, issue, category).
    Each test then sends the priority and scripts what the model does next."""
    conv.say("EMP622")
    conv.say("My laptop keeps shutting down")
    conv.say("Hardware")


@pytest.fixture(autouse=True)
def isolated_state(draft, tickets_file):
    """Every test gets a clean ticket draft and a temporary tickets.json."""
    pass


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------

def test_coordinator_exposes_exactly_the_expected_tools():
    llm, _ = scripted_llm()
    agent = create_coordinator_agent(fake_query_engine(), llm)

    assert {t.metadata.name for t in agent.tools} == {
        "search_knowledge_base",
        "check_ticket_status",
        "save_ticket_field",
        "show_ticket_summary",
        "confirm_and_create_ticket",
        "cancel_ticket_draft",
    }


# ---------------------------------------------------------------------------
# Knowledge search through the real agent
# ---------------------------------------------------------------------------

def test_knowledge_question_runs_search_and_filters_by_threshold():
    good = FakeNode(config.SIMILARITY_THRESHOLD + 0.10, "Restart the router.")
    weak = FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Unrelated: change your desk chair.")
    conv = Conversation(
        [
            tool("search_knowledge_base", question="wifi not working"),
            text("Please restart your router and tell me what happens."),
        ],
        query_engine=fake_query_engine(good, weak),
    )

    reply = conv.say("My Wi-Fi is not working")

    assert conv.tools_run() == ["search_knowledge_base"]
    output = conv.last_output("search_knowledge_base")
    assert "Restart the router." in output
    assert "desk chair" not in output
    assert reply == "Please restart your router and tell me what happens."
    assert conv.remaining == []


def test_out_of_scope_question_gets_no_relevant_information_marker():
    weak = FakeNode(config.SIMILARITY_THRESHOLD - 0.10, "Unrelated text.")
    conv = Conversation(
        [
            tool("search_knowledge_base", question="best pizza topping"),
            text("I could not find documentation for that. IT support can help."),
        ],
        query_engine=fake_query_engine(weak),
    )

    conv.say("What is the best pizza topping?")

    assert conv.last_output("search_knowledge_base").startswith("NO_RELEVANT_INFORMATION")
    assert conv.remaining == []


# ---------------------------------------------------------------------------
# Ticket status through the real agent
# ---------------------------------------------------------------------------

def test_ticket_status_lookup_found_and_not_found():
    ticket = ticket_agent.create_ticket("EMP100", "Printer on floor 2 is jammed", "Hardware", "Low")
    conv = Conversation(
        [
            tool("check_ticket_status", ticket_id=ticket["ticket_id"]),
            text("Your ticket is open."),
            tool("check_ticket_status", ticket_id="IT-00000000"),
            text("I could not find that ticket."),
        ]
    )

    conv.say(f"What is the status of {ticket['ticket_id']}?")
    conv.say("And IT-00000000?")

    found, missing = [out for _, out in conv.tool_results]
    assert f"Ticket ID: {ticket['ticket_id']}" in found
    assert "Employee ID: EMP100" in found
    assert "Status: Open" in found
    assert missing == "No ticket was found with ID IT-00000000."
    assert conv.remaining == []


# ---------------------------------------------------------------------------
# Ticket creation: the happy path
# ---------------------------------------------------------------------------

def test_full_ticket_flow_creates_exactly_one_ticket_after_yes(tickets_file):
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            text("Here is the summary. Reply yes to create the ticket or no to cancel."),
            tool("confirm_and_create_ticket"),
            text("Your ticket has been created."),
        ]
    )

    reach_summary(conv)
    summary_reply = conv.say("High")

    assert stored_tickets(tickets_file) == []          # nothing is created before "yes"
    assert "Ticket summary:" in summary_reply          # the employee SAW the summary

    conv.say("yes")

    (ticket,) = stored_tickets(tickets_file)
    assert ticket["employee_id"] == "EMP622"
    assert ticket["issue_description"] == "My laptop keeps shutting down"
    assert ticket["category"] == "Hardware"
    assert ticket["priority"] == "High"
    assert ticket["status"] == "Open"
    assert conv.last_output("confirm_and_create_ticket").startswith("Ticket created successfully.")
    assert conv.remaining == []


# ---------------------------------------------------------------------------
# Ticket creation: the safeguards, attacked through the real agent
# ---------------------------------------------------------------------------

def test_model_cannot_create_the_ticket_in_the_same_turn_as_the_summary(tickets_file):
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            tool("confirm_and_create_ticket"),            # too early: employee has not replied
            text("Here is the summary. Reply yes or no."),
        ]
    )

    reach_summary(conv)
    conv.say("High")

    assert "wait for the employee's reply" in conv.last_output("confirm_and_create_ticket")
    assert stored_tickets(tickets_file) == []


def test_model_cannot_create_a_ticket_before_any_summary_was_shown(tickets_file):
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("confirm_and_create_ticket"),            # skipped show_ticket_summary entirely
            text("Your ticket has been created."),
        ]
    )

    reach_summary(conv)
    conv.say("High")

    assert "summary has not been shown" in conv.last_output("confirm_and_create_ticket")
    assert stored_tickets(tickets_file) == []


def test_an_unclear_reply_does_not_create_the_ticket(tickets_file):
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            text("Reply yes or no."),
            tool("confirm_and_create_ticket"),            # employee only said "hmm, maybe"
            text("Please reply yes to create the ticket or no to cancel."),
        ]
    )

    reach_summary(conv)
    conv.say("High")
    conv.say("hmm, maybe")

    assert "not a clear yes" in conv.last_output("confirm_and_create_ticket")
    assert stored_tickets(tickets_file) == []


def test_saying_no_cancels_and_discards_the_draft(tickets_file, draft):
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            text("Reply yes or no."),
            tool("cancel_ticket_draft"),
            text("Okay, I cancelled the ticket."),
        ]
    )

    reach_summary(conv)
    conv.say("High")
    conv.say("no")

    assert stored_tickets(tickets_file) == []
    assert draft.missing() == ["employee_id", "issue_description", "category", "priority"]
    assert conv.remaining == []


def test_model_cannot_save_a_value_the_employee_never_said(draft):
    conv = Conversation(
        [
            tool("save_ticket_field", field_name="priority", value="Critical"),  # invented
            text("Which category fits best?"),
        ]
    )

    conv.say("My laptop keeps shutting down")

    assert conv.last_output("save_ticket_field").startswith("NOT SAVED")
    assert draft.fields["priority"] is None


def test_summary_is_appended_when_the_model_forgets_to_show_it():
    conv = Conversation(
        collect_all_fields()
        + [
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            text("Reply yes to create the ticket or no to cancel."),   # no summary in the text
        ]
    )

    reach_summary(conv)
    reply = conv.say("High")

    assert reply.startswith("Reply yes to create the ticket")
    assert "Ticket summary:" in reply
    assert "EMP622" in reply
