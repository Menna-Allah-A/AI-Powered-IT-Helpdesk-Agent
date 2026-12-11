"""Golden tests for Stage 2b (extracting the ticket draft from the Coordinator).

They pin down, as literals, everything about the Coordinator's ticket-draft
machinery that the refactoring must not change:

  * the public names other code imports from src.agents.coordinator_agent
  * the Coordinator's system prompt and the six tools' names, descriptions,
    argument schemas and signatures (stored in tests/golden/)
  * what a TicketDraft holds and how it behaves
  * the exact text every ticket tool returns, including every refusal
  * the confirmation rules (summary shown, later turn, explicit yes)
  * today's behaviour that all Coordinators share ONE module-level draft

They were written against the code as it is today and pass on it unchanged.
If one of them fails after a refactoring step, behaviour changed: stop and
look at WHY. Never edit an expectation just to make a test pass.

The golden files are compared, never regenerated, by these tests.
"""

import hashlib
import inspect
import json
from pathlib import Path

import pytest
from llama_index.core.llms import MockLLM

import src.agents.coordinator_agent as coordinator_agent
import src.agents.ticket_agent as ticket_agent
from src.agents.coordinator_agent import (
    FIELD_VALIDATORS,
    YES_WORDS,
    TicketDraft,
    begin_user_turn,
    create_coordinator_agent,
    ensure_summary_shown,
    ticket_draft,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

# Resolved when this module is imported, i.e. BEFORE any test redirects ticket
# storage to a temporary file. This is the real data/tickets.json.
REAL_TICKETS_FILE = ticket_agent.TICKETS_FILE.resolve()

FIELD_NAMES = ["employee_id", "issue_description", "category", "priority"]
ALL_FIELDS_MESSAGE = "EMP622 My laptop keeps shutting down Hardware High"


# ---------------------------------------------------------------------------
# Safety nets for the tests themselves
# ---------------------------------------------------------------------------

def fingerprint(path):
    if not path.exists():
        return ("missing",)
    return ("present", path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture(scope="module", autouse=True)
def real_tickets_file_is_never_touched():
    before = fingerprint(REAL_TICKETS_FILE)
    yield
    assert fingerprint(REAL_TICKETS_FILE) == before, "a test modified the real tickets file"


@pytest.fixture(autouse=True)
def isolated_state(draft, tickets_file):
    """Clean module-level draft and a temporary tickets file for every test."""
    assert ticket_agent.TICKETS_FILE != REAL_TICKETS_FILE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_agent():
    return create_coordinator_agent(query_engine=None, llm=MockLLM())


def fill_draft(tools, say, message=ALL_FIELDS_MESSAGE):
    """The employee gives all four fields in one message; the model saves them."""
    say(message)
    for name, value in zip(FIELD_NAMES, ["EMP622", "My laptop keeps shutting down", "Hardware", "High"]):
        tools["save_ticket_field"](name, value)


def ready_to_confirm(tools, say, reply):
    """Fields saved, summary shown, then the employee's NEXT message is `reply`."""
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say(reply)


def stored_tickets(tickets_file):
    return json.loads(tickets_file.read_text(encoding="utf-8")) if tickets_file.exists() else []


# ---------------------------------------------------------------------------
# Public names and signatures
# ---------------------------------------------------------------------------

def test_public_names_are_importable_from_the_coordinator_module():
    for name in [
        "TicketDraft", "YES_WORDS", "FIELD_VALIDATORS", "ticket_draft",
        "begin_user_turn", "ensure_summary_shown", "create_coordinator_agent",
    ]:
        assert hasattr(coordinator_agent, name), name

    assert isinstance(ticket_draft, TicketDraft)
    assert coordinator_agent.ticket_draft is ticket_draft


def test_yes_words_are_unchanged():
    assert YES_WORDS == {
        "yes", "y", "yes please", "confirm", "confirmed",
        "ok", "okay", "sure", "create it", "yes create it",
    }


def test_field_validators_are_unchanged():
    assert list(FIELD_VALIDATORS) == FIELD_NAMES
    assert FIELD_VALIDATORS["employee_id"] is ticket_agent.validate_employee_id
    assert FIELD_VALIDATORS["issue_description"] is ticket_agent.validate_issue_description
    assert FIELD_VALIDATORS["category"] is ticket_agent.validate_category
    assert FIELD_VALIDATORS["priority"] is ticket_agent.validate_priority


def test_create_coordinator_agent_still_takes_query_engine_and_llm_first():
    parameters = list(inspect.signature(create_coordinator_agent).parameters.values())

    assert [p.name for p in parameters[:2]] == ["query_engine", "llm"]
    # Anything added later must be optional, so existing calls keep working.
    assert all(p.default is not inspect.Parameter.empty for p in parameters[2:])


# ---------------------------------------------------------------------------
# System prompt and tool definitions (golden files)
# ---------------------------------------------------------------------------

def test_system_prompt_matches_the_golden_file():
    golden = (GOLDEN_DIR / "coordinator_system_prompt.txt").read_text(encoding="utf-8")

    # The file has one trailing newline added for Git; the prompt itself has none.
    assert build_agent().system_prompt + "\n" == golden


def test_agent_and_tool_definitions_match_the_golden_file():
    golden = json.loads((GOLDEN_DIR / "coordinator_tools.json").read_text(encoding="utf-8"))
    agent = build_agent()

    assert {"name": agent.name, "description": agent.description} == golden["agent"]
    assert [
        {
            "name": t.metadata.name,
            "description": t.metadata.description,
            "parameters": t.metadata.get_parameters_dict(),
            "return_direct": t.metadata.return_direct,
            "signature": str(inspect.signature(t.fn)),
            "function_name": t.fn.__name__,
        }
        for t in agent.tools
    ] == golden["tools"]


# ---------------------------------------------------------------------------
# TicketDraft
# ---------------------------------------------------------------------------

def test_a_new_draft_starts_empty():
    d = TicketDraft()

    assert d.turn == 0
    assert d.last_message == ""
    assert d.summary_turn is None
    assert d.fields == {
        "employee_id": None, "issue_description": None, "category": None, "priority": None,
    }
    assert list(d.fields) == FIELD_NAMES
    assert d.missing() == FIELD_NAMES


def test_missing_lists_unsaved_fields_in_field_order():
    d = TicketDraft()
    d.fields["priority"] = "High"
    d.fields["employee_id"] = "EMP622"

    assert d.missing() == ["issue_description", "category"]


def test_reset_clears_fields_and_summary_but_keeps_the_turn_and_message():
    d = TicketDraft()
    d.fields.update(employee_id="EMP622", category="Hardware")
    d.summary_turn = 3
    d.turn = 5
    d.last_message = "hello"

    d.reset()

    assert d.fields == {name: None for name in FIELD_NAMES}
    assert d.summary_turn is None
    assert d.turn == 5
    assert d.last_message == "hello"


def test_summary_text_has_the_exact_format():
    d = TicketDraft()
    d.fields.update(
        employee_id="EMP622",
        issue_description="My laptop keeps shutting down",
        category="Hardware",
        priority="High",
    )

    assert d.summary_text() == (
        "Ticket summary:\n"
        "- Employee ID: EMP622\n"
        "- Issue: My laptop keeps shutting down\n"
        "- Category: Hardware\n"
        "- Priority: High"
    )


def test_every_draft_instance_has_its_own_state():
    first, second = TicketDraft(), TicketDraft()

    first.fields["priority"] = "High"
    first.summary_turn = 2
    first.turn = 9

    assert second.fields["priority"] is None
    assert second.summary_turn is None
    assert second.turn == 0


# ---------------------------------------------------------------------------
# begin_user_turn and ensure_summary_shown (the glue main.py calls)
# ---------------------------------------------------------------------------

def test_begin_user_turn_counts_turns_and_remembers_the_latest_message(draft):
    assert draft is ticket_draft

    begin_user_turn("first message")
    begin_user_turn("second message")

    assert draft.turn == 2
    assert draft.last_message == "second message"


def test_ensure_summary_shown_leaves_a_reply_alone_when_no_summary_was_made(draft):
    draft.turn = 4

    assert ensure_summary_shown("Which category?") == "Which category?"


def test_ensure_summary_shown_leaves_a_reply_that_already_has_the_summary(draft):
    draft.fields.update(employee_id="EMP622", issue_description="x" * 12, category="Hardware", priority="High")
    draft.turn = draft.summary_turn = 4

    reply = "Ticket summary for EMP622. Reply yes or no."
    assert ensure_summary_shown(reply) == reply


def test_ensure_summary_shown_appends_the_summary_when_the_reply_lacks_it(draft):
    draft.fields.update(
        employee_id="EMP622",
        issue_description="My laptop keeps shutting down",
        category="Hardware",
        priority="High",
    )
    draft.turn = draft.summary_turn = 4

    assert ensure_summary_shown("Reply yes or no.  \n") == (
        "Reply yes or no.\n\n" + draft.summary_text()
    )


def test_ensure_summary_shown_ignores_a_summary_from_an_earlier_turn(draft):
    draft.fields.update(employee_id="EMP622", issue_description="x" * 12, category="Hardware", priority="High")
    draft.summary_turn = 3
    draft.turn = 4

    assert ensure_summary_shown("Anything else?") == "Anything else?"


# ---------------------------------------------------------------------------
# Tool outputs: save_ticket_field
# ---------------------------------------------------------------------------

def test_save_unknown_field(tools, say):
    say("whatever")

    assert tools["save_ticket_field"]("colour", "red") == (
        "Unknown field 'colour'. Valid fields: employee_id, issue_description, category, priority."
    )


def test_save_a_value_the_validator_rejects(tools, say):
    say("Fancy")

    assert tools["save_ticket_field"]("category", "Fancy") == (
        "NOT SAVED. Invalid category. Choose one of: Hardware, Software, Network, Access, Other."
        " Ask the employee again."
    )


def test_save_a_value_the_employee_did_not_say(tools, say, draft):
    say("hello there")

    assert tools["save_ticket_field"]("employee_id", "EMP622") == (
        "NOT SAVED. The employee did not provide the employee_id in their latest message. "
        "Never guess it. Ask them for it."
    )
    assert draft.fields["employee_id"] is None


def test_save_progress_messages_list_what_is_still_missing(tools, say):
    say(ALL_FIELDS_MESSAGE)
    save = tools["save_ticket_field"]

    assert save("employee_id", "EMP622") == (
        "Saved employee_id. Still missing: issue_description, category, priority. Ask for the next one."
    )
    assert save("category", "Hardware") == (
        "Saved category. Still missing: issue_description, priority. Ask for the next one."
    )
    assert save("issue_description", "My laptop keeps shutting down") == (
        "Saved issue_description. Still missing: priority. Ask for the next one."
    )
    assert save("priority", "High") == "Saved. All fields collected. Call show_ticket_summary next."


def test_save_checks_whole_words_for_short_fields(tools, say, draft):
    say("My category is Hardwarexyz")          # "Hardware" is only part of a longer word

    assert tools["save_ticket_field"]("category", "Hardware").startswith("NOT SAVED.")
    assert draft.fields["category"] is None


# ---------------------------------------------------------------------------
# Tool outputs: show_ticket_summary
# ---------------------------------------------------------------------------

def test_summary_is_refused_while_fields_are_missing(tools, say):
    say("EMP622 Hardware")
    tools["save_ticket_field"]("employee_id", "EMP622")
    tools["save_ticket_field"]("category", "Hardware")

    assert tools["show_ticket_summary"]() == (
        "Cannot show summary yet. Missing: issue_description, priority."
    )


def test_summary_text_and_the_turn_it_was_shown_on(tools, say, draft):
    fill_draft(tools, say)

    assert tools["show_ticket_summary"]() == (
        "Show this summary to the employee exactly, then ask them to reply yes to create the "
        "ticket or no to cancel. Do NOT create the ticket in this turn.\n\n"
        "Ticket summary:\n"
        "- Employee ID: EMP622\n"
        "- Issue: My laptop keeps shutting down\n"
        "- Category: Hardware\n"
        "- Priority: High"
    )
    assert draft.summary_turn == draft.turn == 1


# ---------------------------------------------------------------------------
# Tool outputs: confirm_and_create_ticket (every refusal, then success)
# ---------------------------------------------------------------------------

def test_create_is_refused_while_fields_are_missing(tools, say, tickets_file):
    say("yes")

    assert tools["confirm_and_create_ticket"]() == "Cannot create ticket: some fields are still missing."
    assert stored_tickets(tickets_file) == []


def test_create_is_refused_when_no_summary_was_shown(tools, say, tickets_file):
    fill_draft(tools, say)

    assert tools["confirm_and_create_ticket"]() == (
        "Cannot create ticket: the summary has not been shown yet."
    )
    assert stored_tickets(tickets_file) == []


def test_create_is_refused_in_the_same_turn_as_the_summary(tools, say, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()

    assert tools["confirm_and_create_ticket"]() == (
        "Cannot create ticket: wait for the employee's reply to the summary."
    )
    assert stored_tickets(tickets_file) == []


@pytest.mark.parametrize(
    "reply",
    ["no", "maybe", "yes please do", "yes, create it", "ok then", "", "yess"],
)
def test_create_is_refused_unless_the_reply_is_exactly_a_yes_word(tools, say, tickets_file, reply):
    ready_to_confirm(tools, say, reply)

    assert tools["confirm_and_create_ticket"]() == (
        "Cannot create ticket: the employee's latest message is not a clear yes. "
        "Ask them to reply 'yes' to create or 'no' to cancel."
    )
    assert stored_tickets(tickets_file) == []


@pytest.mark.parametrize(
    "reply",
    ["yes", "Yes", "  YES  ", "y", "Yes!", "ok.", "OK!!", "Okay", "sure", "Confirm", "confirmed",
     "yes please", "Create it", "yes create it"],
)
def test_create_accepts_yes_words_ignoring_case_spaces_and_final_punctuation(
    tools, say, tickets_file, reply
):
    ready_to_confirm(tools, say, reply)

    result = tools["confirm_and_create_ticket"]()

    assert result.startswith("Ticket created successfully.\nTicket ID: IT-")
    assert result.endswith("\nStatus: Open")
    assert len(stored_tickets(tickets_file)) == 1


def test_a_created_ticket_has_the_collected_values_and_the_draft_is_reset(
    tools, say, tickets_file, draft
):
    ready_to_confirm(tools, say, "yes")

    result = tools["confirm_and_create_ticket"]()

    (ticket,) = stored_tickets(tickets_file)
    assert result == f"Ticket created successfully.\nTicket ID: {ticket['ticket_id']}\nStatus: Open"
    assert ticket["employee_id"] == "EMP622"
    assert ticket["issue_description"] == "My laptop keeps shutting down"
    assert ticket["category"] == "Hardware"
    assert ticket["priority"] == "High"
    assert ticket["status"] == "Open"
    assert draft.fields == {name: None for name in FIELD_NAMES}
    assert draft.summary_turn is None


def test_the_same_draft_cannot_create_a_second_ticket(tools, say, tickets_file):
    ready_to_confirm(tools, say, "yes")
    tools["confirm_and_create_ticket"]()
    say("yes")

    assert tools["confirm_and_create_ticket"]() == "Cannot create ticket: some fields are still missing."
    assert len(stored_tickets(tickets_file)) == 1


def test_changing_a_field_after_the_summary_requires_a_new_summary(tools, say, tickets_file, draft):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("Actually the priority is Low")

    assert tools["save_ticket_field"]("priority", "Low").startswith("Saved")
    assert draft.summary_turn is None

    say("yes")
    assert tools["confirm_and_create_ticket"]() == (
        "Cannot create ticket: the summary has not been shown yet."
    )
    assert stored_tickets(tickets_file) == []


# ---------------------------------------------------------------------------
# Tool outputs: cancel_ticket_draft
# ---------------------------------------------------------------------------

def test_cancel_discards_the_draft(tools, say, draft, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()

    assert tools["cancel_ticket_draft"]() == "Ticket draft cancelled. Nothing was created."
    assert draft.fields == {name: None for name in FIELD_NAMES}
    assert draft.summary_turn is None
    assert stored_tickets(tickets_file) == []


# ---------------------------------------------------------------------------
# Today's behaviour: every Coordinator shares ONE module-level draft
# ---------------------------------------------------------------------------

def test_coordinators_share_the_module_level_draft(say, draft):
    """Pins the CURRENT default. A later change may let a caller pass its own
    draft, but a Coordinator created the usual way must keep using this one."""
    first = {t.metadata.name: t.fn for t in build_agent().tools}
    second = {t.metadata.name: t.fn for t in build_agent().tools}

    say("EMP622")
    first["save_ticket_field"]("employee_id", "EMP622")

    assert draft.fields["employee_id"] == "EMP622"
    assert second["show_ticket_summary"]() == (
        "Cannot show summary yet. Missing: issue_description, category, priority."
    )


def test_building_a_coordinator_does_not_touch_the_draft(draft):
    draft.fields["category"] = "Hardware"
    draft.summary_turn = 7
    draft.turn = 9
    draft.last_message = "kept"

    build_agent()

    assert coordinator_agent.ticket_draft is draft
    assert draft.fields["category"] == "Hardware"
    assert (draft.summary_turn, draft.turn, draft.last_message) == (7, 9, "kept")
