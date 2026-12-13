"""Troubleshooting -> ticket: the escalation path of the Coordinator.

What these tests prove:
  * the system prompt tells the model WHEN to offer a ticket, how to carry the
    conversation into ticket creation, and what to say afterwards, and it
    still contains every ticket safeguard instruction
  * the real tools support the whole journey in one conversation: search,
    a failed fix, a second search with nothing relevant, an offered ticket,
    the ticket fields, the summary, an explicit yes, the ticket, and a
    status lookup. The confirmation safeguards stay in force throughout.

What they do NOT prove: that the real model follows the prompt. The model is
replaced by a script here. Only a real run with Groq shows that (see the demo
steps that come with this change).
"""

import json
from types import SimpleNamespace

import pytest
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock
from llama_index.core.llms import MockLLM
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.memory import Memory

import asyncio

from src import config
import src.agents.ticket_agent as ticket_agent
from src.agents.coordinator_agent import (
    begin_user_turn,
    create_coordinator_agent,
    ensure_summary_shown,
)

PROBLEM = "My Wi-Fi keeps disconnecting every few minutes on my work laptop"


@pytest.fixture(autouse=True)
def isolated_state(draft, tickets_file):
    """Clean module-level draft and a temporary tickets file for every test."""


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------

@pytest.fixture
def prompt():
    return create_coordinator_agent(query_engine=None, llm=MockLLM()).system_prompt


def test_prompt_says_when_to_offer_a_ticket(prompt):
    assert "WHEN TO OFFER A TICKET:" in prompt
    assert "the documented steps did not solve the problem" in prompt
    assert "no further documented step to suggest" in prompt
    assert "when no relevant documentation was found" in prompt
    assert "asks for a technician or for human help" in prompt
    assert "Do not start collecting ticket fields until the employee agrees" in prompt


def test_prompt_never_ends_troubleshooting_in_a_dead_end(prompt):
    assert "explain that IT support is needed and offer to create a support ticket" in prompt
    assert "search again and provide the next relevant documented action" in prompt
    assert "Always search with the full problem" in prompt


def test_prompt_tells_the_model_to_pass_the_employees_exact_words(prompt):
    assert "pass the employee's words exactly as they wrote them" in prompt
    assert "Only words from the employee's latest message can be saved" in prompt
    assert "describe it again in one sentence for the ticket" in prompt


def test_prompt_tells_the_model_what_to_say_once_the_ticket_exists(prompt):
    assert "tell the employee the ticket ID and that they can ask for its status at any time" in prompt


@pytest.mark.parametrize(
    "safeguard",
    [
        "collect these four fields one at a time, in this order: employee_id, issue_description, category, priority",
        "Never guess or choose a field value yourself. Every value must come from the employee's own words.",
        "Save every answer with save_ticket_field.",
        "call show_ticket_summary, show it, and ask the employee to reply yes or no.",
        "Only call confirm_and_create_ticket in the message AFTER the employee replied yes.",
        "call cancel_ticket_draft",
        "Never invent a ticket ID or claim a ticket was created unless confirm_and_create_ticket returned one.",
        "For existing ticket enquiries, use check_ticket_status.",
        "Base your technical instructions only on the returned documentation.",
        "Never invent technical steps or solutions.",
    ],
)
def test_prompt_still_contains_every_safeguard_instruction(prompt, safeguard):
    assert safeguard in prompt


# ---------------------------------------------------------------------------
# Helpers: a scripted model driving the REAL Coordinator tools
# ---------------------------------------------------------------------------

def tool(name, **kwargs):
    return ("tool", name, kwargs)


def text(reply):
    return ("text", reply)


def scripted_llm(*steps):
    remaining = list(steps)

    def generate(messages, **kwargs):
        step = remaining.pop(0)
        if step[0] == "tool":
            arguments = {k: (v() if callable(v) else v) for k, v in step[2].items()}
            block = ToolCallBlock(tool_name=step[1], tool_kwargs=arguments, tool_call_id=f"call-{len(remaining)}")
            return ChatMessage(role=MessageRole.ASSISTANT, blocks=[block])
        return ChatMessage(role=MessageRole.ASSISTANT, content=step[1])

    return MockFunctionCallingLLM(response_generator=generate), remaining


class FakeNode:
    def __init__(self, score, text):
        self.score = score
        self._text = text

    def get_content(self):
        return self._text


class ScriptedEngine:
    """Returns the next prepared list of nodes on each search."""

    def __init__(self, *results):
        self._results = list(results)
        self.questions = []
        self.retriever = SimpleNamespace(retrieve=self._retrieve)

    def _retrieve(self, question):
        self.questions.append(question)
        return list(self._results.pop(0))


class Conversation:
    def __init__(self, steps, engine):
        llm, self.remaining = scripted_llm(*steps)
        self.agent = create_coordinator_agent(engine, llm)
        self.memory = Memory.from_defaults(session_id="test", token_limit=40000)
        self.tool_results = []

    def say(self, message):
        begin_user_turn(message)
        return asyncio.run(self._run(message))

    async def _run(self, message):
        handler = self.agent.run(user_msg=message, memory=self.memory)
        async for event in handler.stream_events():
            if isinstance(event, ToolCallResult):
                self.tool_results.append((event.tool_name, str(event.tool_output.content)))
        return ensure_summary_shown(str(await handler))

    def outputs(self, tool_name):
        return [out for name, out in self.tool_results if name == tool_name]


def stored_tickets():
    path = ticket_agent.TICKETS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


GOOD = FakeNode(config.SIMILARITY_THRESHOLD + 0.3, "Restart the router, then reconnect to the Wi-Fi network.")
WEAK = FakeNode(config.SIMILARITY_THRESHOLD - 0.1, "Unrelated text.")


# ---------------------------------------------------------------------------
# The whole journey, through the real tools
# ---------------------------------------------------------------------------

def test_failed_troubleshooting_leads_to_a_ticket_and_a_status_lookup(tickets_file):
    engine = ScriptedEngine([GOOD], [WEAK])
    conv = Conversation(
        [
            # 1. problem reported: search, first documented step
            tool("search_knowledge_base", question="Wi-Fi keeps disconnecting on work laptop"),
            text("Please restart your router and reconnect. Does that help?"),
            # 2. step failed: search again with the full problem, nothing further is documented
            tool("search_knowledge_base", question="Wi-Fi keeps disconnecting on work laptop after router restart"),
            text("I have no further documented steps. Would you like me to create a support ticket?"),
            # 3. employee agrees: start the ticket
            text("What is your employee ID?"),
            tool("save_ticket_field", field_name="employee_id", value="EMP622"),
            text("Please describe the problem in one sentence for the ticket."),
            tool("save_ticket_field", field_name="issue_description", value=PROBLEM),
            text("Which category fits best: Hardware, Software, Network, Access or Other?"),
            tool("save_ticket_field", field_name="category", value="Network"),
            text("How urgent is it: Low, Medium, High or Critical?"),
            tool("save_ticket_field", field_name="priority", value="High"),
            tool("show_ticket_summary"),
            text("Here is the summary. Reply yes to create the ticket or no to cancel."),
            # 4. explicit yes in a later message
            tool("confirm_and_create_ticket"),
            text("Your ticket has been created."),
            # 5. status lookup with the real ticket ID
            tool("check_ticket_status", ticket_id=lambda: stored_tickets()[0]["ticket_id"]),
            text("Your ticket is open."),
        ],
        engine,
    )

    conv.say("My Wi-Fi keeps disconnecting")
    conv.say("I restarted the router and it is still disconnecting")
    assert conv.outputs("search_knowledge_base")[0].startswith("Document 1:\nRestart the router")
    assert conv.outputs("search_knowledge_base")[1].startswith("NO_RELEVANT_INFORMATION")
    assert stored_tickets() == []                       # offering a ticket creates nothing

    conv.say("yes please create a ticket")
    conv.say("EMP622")
    conv.say(PROBLEM)
    conv.say("Network")
    summary_reply = conv.say("High")
    assert "Ticket summary:" in summary_reply and PROBLEM in summary_reply
    assert stored_tickets() == []                       # still nothing before the yes

    conv.say("yes")
    (ticket,) = stored_tickets()
    assert (ticket["employee_id"], ticket["issue_description"]) == ("EMP622", PROBLEM)
    assert (ticket["category"], ticket["priority"], ticket["status"]) == ("Network", "High", "Open")

    conv.say(f"What is the status of {ticket['ticket_id']}?")
    status = conv.outputs("check_ticket_status")[0]
    assert f"Ticket ID: {ticket['ticket_id']}" in status
    assert "Status: Open" in status
    assert conv.remaining == []                         # the model was asked exactly as often as scripted


def test_a_paraphrased_description_is_refused_and_the_exact_words_are_then_accepted(tickets_file):
    """Why the prompt says to pass the employee's words exactly: a model that
    rewrites the description is refused by the guard, and recovers by saving
    what the employee actually wrote."""
    conv = Conversation(
        [
            tool("save_ticket_field", field_name="issue_description", value="Unstable wireless connection on laptop"),
            tool("save_ticket_field", field_name="issue_description", value=PROBLEM),
            text("Thanks. Which category fits best?"),
        ],
        ScriptedEngine(),
    )

    conv.say(PROBLEM)

    refused, accepted = conv.outputs("save_ticket_field")
    assert refused.startswith("NOT SAVED. The employee did not provide the issue_description")
    assert accepted.startswith("Saved issue_description.")
    assert conv.remaining == []


def test_declining_the_offer_creates_nothing(tickets_file, draft):
    conv = Conversation(
        [
            tool("search_knowledge_base", question="coffee machine broken"),
            text("I could not find documentation for that. Would you like me to create a support ticket?"),
            text("Okay, no problem. Let me know if you need anything else."),
        ],
        ScriptedEngine([WEAK]),
    )

    conv.say("The office coffee machine is broken")
    conv.say("no thanks")

    assert stored_tickets() == []
    assert draft.fields == {name: None for name in ["employee_id", "issue_description", "category", "priority"]}
    assert conv.remaining == []
