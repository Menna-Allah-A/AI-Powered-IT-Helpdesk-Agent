"""Tests for the TicketDraft lifecycle methods (Patch 3a).

The ticket lifecycle used to live inside the Coordinator's tool functions and
operated on one module-level draft. It now lives in methods of TicketDraft,
and the Coordinator's tools and wrappers delegate to them. These tests check
that NOTHING a caller can observe changed:

  * every return value and every user-facing message, character for character
  * every state change (fields, turn, last message, summary turn)
  * every stored ticket
  * the public names, and that the tools still act on the module-level draft

OriginalBehaviour below is a frozen copy of the lifecycle code exactly as it
was before the move. The new methods are compared against it, step by step,
on hand-written scenarios and on seeded random conversations.

The last section separates two different safety properties:
  1. a ticket is never created by accident
  2. the module-level draft is never modified unintentionally
"""

import json
import random
import re

import pytest
from llama_index.core.llms import MockLLM

import src.agents.coordinator_agent as coordinator_agent
import src.agents.ticket_agent as ticket_agent
import src.tools.ticket_draft as ticket_draft_module
from src.tools.ticket_draft import FIELD_VALIDATORS, YES_WORDS, TicketDraft

FIELD_NAMES = ["employee_id", "issue_description", "category", "priority"]
ISSUE = "My laptop keeps shutting down"


# ---------------------------------------------------------------------------
# Safety net: every test leaves the module-level draft exactly as it found it
# ---------------------------------------------------------------------------

def global_state():
    g = coordinator_agent.ticket_draft
    return (dict(g.fields), g.summary_turn, g.turn, g.last_message)


def draft_state(d):
    return (dict(d.fields), d.summary_turn, d.turn, d.last_message)


@pytest.fixture(scope="module", autouse=True)
def module_leaves_the_global_draft_untouched():
    """Fails at teardown if ANY test in this file left the module-level draft
    different from how this file found it (including the pinned-hazard test)."""
    before = global_state()
    yield
    assert global_state() == before, "a test left the module-level draft modified"


@pytest.fixture(autouse=True)
def isolated_state(tickets_file):
    """Temporary tickets file, and the module-level draft restored afterwards
    (in place, so nothing holding a reference to it is affected)."""
    g = coordinator_agent.ticket_draft
    fields, summary_turn, turn, last_message = global_state()
    yield
    g.fields.clear()
    g.fields.update(fields)
    g.summary_turn, g.turn, g.last_message = summary_turn, turn, last_message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stored_tickets():
    path = ticket_agent.TICKETS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def draft_with(fields=None, turn=0, last_message="", summary_turn=None):
    d = TicketDraft()
    d.fields.update(fields or {})
    d.turn, d.last_message, d.summary_turn = turn, last_message, summary_turn
    return d


FULL = {
    "employee_id": "EMP622",
    "issue_description": ISSUE,
    "category": "Hardware",
    "priority": "High",
}

SUMMARY = (
    "Ticket summary:\n"
    "- Employee ID: EMP622\n"
    f"- Issue: {ISSUE}\n"
    "- Category: Hardware\n"
    "- Priority: High"
)


def ready_to_confirm(reply, summary_turn=1):
    """A complete draft whose summary was shown, now at the employee's next message."""
    return draft_with(FULL, turn=summary_turn + 1, last_message=reply, summary_turn=summary_turn)


# ---------------------------------------------------------------------------
# The frozen reference: the lifecycle code as it was before Patch 3a
# ---------------------------------------------------------------------------

class OriginalBehaviour:
    """Copy of the original Coordinator lifecycle code, working on a draft it is given."""

    def __init__(self, draft):
        self.ticket_draft = draft

    def begin_user_turn(self, message):
        ticket_draft = self.ticket_draft
        ticket_draft.turn += 1
        ticket_draft.last_message = message

    def ensure_summary_shown(self, reply):
        ticket_draft = self.ticket_draft
        if (
            ticket_draft.summary_turn == ticket_draft.turn
            and str(ticket_draft.fields["employee_id"]) not in reply
        ):
            return reply.rstrip() + "\n\n" + ticket_draft.summary_text()

        return reply

    def save_ticket_field(self, field_name, value):
        ticket_draft = self.ticket_draft
        validator = FIELD_VALIDATORS.get(field_name)

        if validator is None:
            return f"Unknown field '{field_name}'. Valid fields: {', '.join(FIELD_VALIDATORS)}."

        clean_value, error = validator(value)

        if error:
            return f"NOT SAVED. {error} Ask the employee again."

        # The employee must have actually said it in their latest message.
        if field_name == "issue_description":
            said_it = clean_value.lower() in ticket_draft.last_message.lower()
        else:
            said_it = bool(
                re.search(
                    r"\b" + re.escape(clean_value) + r"\b",
                    ticket_draft.last_message,
                    re.IGNORECASE,
                )
            )

        if not said_it:
            return (
                f"NOT SAVED. The employee did not provide the {field_name} "
                "in their latest message. Never guess it. Ask them for it."
            )

        ticket_draft.fields[field_name] = clean_value
        ticket_draft.summary_turn = None  # any change needs a fresh summary

        missing = ticket_draft.missing()

        if missing:
            return f"Saved {field_name}. Still missing: {', '.join(missing)}. Ask for the next one."

        return "Saved. All fields collected. Call show_ticket_summary next."

    def show_ticket_summary(self):
        ticket_draft = self.ticket_draft
        missing = ticket_draft.missing()

        if missing:
            return f"Cannot show summary yet. Missing: {', '.join(missing)}."

        ticket_draft.summary_turn = ticket_draft.turn

        return (
            "Show this summary to the employee exactly, then ask them to "
            "reply yes to create the ticket or no to cancel. Do NOT create "
            "the ticket in this turn.\n\n"
            + ticket_draft.summary_text()
        )

    def confirm_and_create_ticket(self):
        ticket_draft = self.ticket_draft

        if ticket_draft.missing():
            return "Cannot create ticket: some fields are still missing."

        if ticket_draft.summary_turn is None:
            return "Cannot create ticket: the summary has not been shown yet."

        if ticket_draft.turn <= ticket_draft.summary_turn:
            return "Cannot create ticket: wait for the employee's reply to the summary."

        reply = ticket_draft.last_message.strip().lower().rstrip(".!")

        if reply not in YES_WORDS:
            return (
                "Cannot create ticket: the employee's latest message is not a "
                "clear yes. Ask them to reply 'yes' to create or 'no' to cancel."
            )

        f = ticket_draft.fields

        ticket = ticket_agent.create_ticket(
            employee_id=f["employee_id"],
            issue_description=f["issue_description"],
            category=f["category"],
            priority=f["priority"],
        )

        ticket_draft.reset()

        return (
            "Ticket created successfully.\n"
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Status: {ticket['status']}"
        )

    def cancel_ticket_draft(self):
        ticket_draft = self.ticket_draft
        ticket_draft.reset()
        return "Ticket draft cancelled. Nothing was created."


# ---------------------------------------------------------------------------
# begin_turn
# ---------------------------------------------------------------------------

def test_begin_turn_returns_nothing_counts_turns_and_stores_the_message():
    d = TicketDraft()

    assert d.begin_turn("first") is None
    assert d.begin_turn("second") is None

    assert (d.turn, d.last_message) == (2, "second")
    assert d.fields == {name: None for name in FIELD_NAMES}      # nothing else changed
    assert d.summary_turn is None


# ---------------------------------------------------------------------------
# ensure_summary_shown
# ---------------------------------------------------------------------------

def test_ensure_summary_shown_returns_the_reply_unchanged_when_no_summary_was_made():
    d = draft_with(FULL, turn=4)

    assert d.ensure_summary_shown("Which category?") == "Which category?"


def test_ensure_summary_shown_returns_the_reply_unchanged_when_it_already_shows_the_summary():
    d = draft_with(FULL, turn=4, summary_turn=4)
    reply = "Here is the ticket for EMP622. Reply yes or no.  "

    assert d.ensure_summary_shown(reply) == reply


def test_ensure_summary_shown_appends_the_summary_after_trimming_the_reply():
    d = draft_with(FULL, turn=4, summary_turn=4)

    assert d.ensure_summary_shown("Reply yes or no.  \n") == "Reply yes or no.\n\n" + SUMMARY


def test_ensure_summary_shown_ignores_a_summary_from_an_earlier_turn():
    d = draft_with(FULL, turn=5, summary_turn=4)

    assert d.ensure_summary_shown("Anything else?") == "Anything else?"


# ---------------------------------------------------------------------------
# save_field: every message, character for character
# ---------------------------------------------------------------------------

def test_save_field_unknown_field():
    assert TicketDraft().save_field("colour", "red") == (
        "Unknown field 'colour'. Valid fields: employee_id, issue_description, category, priority."
    )


@pytest.mark.parametrize("field_name", [" employee_id", "employee_id ", "Employee_ID", "employee id", ""])
def test_save_field_takes_the_field_name_exactly_as_given(field_name):
    d = draft_with(last_message="EMP622")

    assert d.save_field(field_name, "EMP622") == (
        f"Unknown field '{field_name}'. "
        "Valid fields: employee_id, issue_description, category, priority."
    )
    assert d.fields["employee_id"] is None


@pytest.mark.parametrize(
    "field_name, value, message",
    [
        ("employee_id", "X1",
         "NOT SAVED. Invalid employee ID. It must be EMP followed by 3 to 6 digits, "
         "for example EMP001. Ask the employee again."),
        ("issue_description", "hi",
         "NOT SAVED. The description must contain 10 to 500 characters. Ask the employee again."),
        ("category", "Fancy",
         "NOT SAVED. Invalid category. Choose one of: Hardware, Software, Network, Access, Other. "
         "Ask the employee again."),
        ("priority", "Urgent",
         "NOT SAVED. Invalid priority. Choose one of: Low, Medium, High, Critical. "
         "Ask the employee again."),
    ],
)
def test_save_field_validator_errors(field_name, value, message):
    d = draft_with(last_message=f"{value} {ISSUE} EMP622 Hardware High")

    assert d.save_field(field_name, value) == message
    assert d.fields[field_name] is None


@pytest.mark.parametrize(
    "field_name, value",
    [
        ("employee_id", "EMP622"),
        ("issue_description", ISSUE),
        ("category", "Hardware"),
        ("priority", "High"),
    ],
)
def test_save_field_refuses_a_value_the_employee_did_not_say(field_name, value):
    d = draft_with(last_message="hello there")

    assert d.save_field(field_name, value) == (
        f"NOT SAVED. The employee did not provide the {field_name} "
        "in their latest message. Never guess it. Ask them for it."
    )
    assert d.fields[field_name] is None


def test_save_field_matches_the_issue_description_as_text_ignoring_case():
    d = draft_with(last_message="my LAPTOP keeps shutting down again, help")

    assert d.save_field("issue_description", ISSUE).startswith("Saved issue_description.")
    assert d.fields["issue_description"] == ISSUE


def test_save_field_matches_other_fields_as_whole_words_only():
    d = draft_with(last_message="My category is Hardwarexyz")

    assert d.save_field("category", "Hardware").startswith("NOT SAVED.")


def test_save_field_stores_the_validated_value_not_the_models_spelling():
    d = draft_with(last_message="it is hardware and urgent: high, emp622")

    d.save_field("category", "hardware")
    d.save_field("priority", "high")
    d.save_field("employee_id", "emp622")

    assert (d.fields["category"], d.fields["priority"], d.fields["employee_id"]) == (
        "Hardware", "High", "EMP622",
    )


def test_save_field_progress_messages():
    d = draft_with(last_message=f"EMP622 {ISSUE} Hardware High")

    assert d.save_field("employee_id", "EMP622") == (
        "Saved employee_id. Still missing: issue_description, category, priority. Ask for the next one."
    )
    assert d.save_field("category", "Hardware") == (
        "Saved category. Still missing: issue_description, priority. Ask for the next one."
    )
    assert d.save_field("issue_description", ISSUE) == (
        "Saved issue_description. Still missing: priority. Ask for the next one."
    )
    assert d.save_field("priority", "High") == (
        "Saved. All fields collected. Call show_ticket_summary next."
    )


def test_save_field_overwriting_a_field_still_reports_progress_and_clears_the_summary():
    d = draft_with(FULL, turn=3, last_message="Actually the priority is Low", summary_turn=2)

    assert d.save_field("priority", "Low") == (
        "Saved. All fields collected. Call show_ticket_summary next."
    )
    assert d.fields["priority"] == "Low"
    assert d.summary_turn is None


def test_a_refused_save_leaves_the_summary_turn_alone():
    d = draft_with(FULL, turn=3, last_message="hello", summary_turn=2)

    d.save_field("priority", "Low")                  # not said in the latest message

    assert d.summary_turn == 2
    assert d.fields["priority"] == "High"


# ---------------------------------------------------------------------------
# show_summary
# ---------------------------------------------------------------------------

def test_show_summary_is_refused_while_fields_are_missing():
    d = draft_with({"employee_id": "EMP622", "category": "Hardware"}, turn=2)

    assert d.show_summary() == "Cannot show summary yet. Missing: issue_description, priority."
    assert d.summary_turn is None


def test_show_summary_text_and_the_turn_it_records():
    d = draft_with(FULL, turn=3)

    assert d.show_summary() == (
        "Show this summary to the employee exactly, then ask them to reply yes to create the "
        "ticket or no to cancel. Do NOT create the ticket in this turn.\n\n" + SUMMARY
    )
    assert d.summary_turn == 3


# ---------------------------------------------------------------------------
# confirm_and_create: every refusal, every accepted reply, the success text
# ---------------------------------------------------------------------------

def test_confirm_is_refused_while_fields_are_missing():
    d = draft_with({"employee_id": "EMP622"}, turn=3, last_message="yes", summary_turn=2)

    assert d.confirm_and_create() == "Cannot create ticket: some fields are still missing."
    assert stored_tickets() == []


def test_confirm_is_refused_before_any_summary():
    d = draft_with(FULL, turn=3, last_message="yes")

    assert d.confirm_and_create() == "Cannot create ticket: the summary has not been shown yet."
    assert stored_tickets() == []


@pytest.mark.parametrize("turn", [2, 1])
def test_confirm_is_refused_in_the_turn_of_the_summary_or_earlier(turn):
    d = draft_with(FULL, turn=turn, last_message="yes", summary_turn=2)

    assert d.confirm_and_create() == (
        "Cannot create ticket: wait for the employee's reply to the summary."
    )
    assert stored_tickets() == []


@pytest.mark.parametrize(
    "reply",
    ["no", "maybe", "yes please do", "yes, create it", "ok then", "", "yess", "  ", "y es"],
)
def test_confirm_is_refused_unless_the_reply_is_exactly_a_yes_word(reply):
    d = ready_to_confirm(reply)

    assert d.confirm_and_create() == (
        "Cannot create ticket: the employee's latest message is not a clear yes. "
        "Ask them to reply 'yes' to create or 'no' to cancel."
    )
    assert stored_tickets() == []
    assert d.fields == FULL                      # a refusal changes nothing


@pytest.mark.parametrize(
    "reply",
    sorted(YES_WORDS)
    + ["Yes", "  YES  ", "Yes!", "ok.", "OK!!", "CONFIRMED", "Create it.", "yes create it!"],
)
def test_confirm_accepts_every_yes_word_ignoring_case_spaces_and_final_punctuation(reply):
    d = ready_to_confirm(reply)

    result = d.confirm_and_create()

    (ticket,) = stored_tickets()
    assert result == f"Ticket created successfully.\nTicket ID: {ticket['ticket_id']}\nStatus: Open"


def test_confirm_stores_exactly_the_collected_values_and_resets_the_draft():
    d = ready_to_confirm("yes")

    d.confirm_and_create()

    (ticket,) = stored_tickets()
    assert {k: v for k, v in ticket.items() if k not in ("ticket_id", "created_at")} == {
        "employee_id": "EMP622",
        "issue_description": ISSUE,
        "category": "Hardware",
        "priority": "High",
        "status": "Open",
    }
    assert re.fullmatch(r"IT-[0-9A-F]{8}", ticket["ticket_id"])
    assert d.fields == {name: None for name in FIELD_NAMES}
    assert d.summary_turn is None
    assert (d.turn, d.last_message) == (2, "yes")        # reset keeps the turn bookkeeping


def test_confirm_cannot_create_a_second_ticket_from_the_same_draft():
    d = ready_to_confirm("yes")
    d.confirm_and_create()

    assert d.confirm_and_create() == "Cannot create ticket: some fields are still missing."
    assert len(stored_tickets()) == 1


# ---------------------------------------------------------------------------
# cancel
# ---------------------------------------------------------------------------

def test_cancel_returns_the_message_and_discards_the_draft():
    d = draft_with(FULL, turn=4, last_message="no", summary_turn=3)

    assert d.cancel() == "Ticket draft cancelled. Nothing was created."
    assert d.fields == {name: None for name in FIELD_NAMES}
    assert d.summary_turn is None
    assert (d.turn, d.last_message) == (4, "no")
    assert stored_tickets() == []


def test_cancel_on_an_empty_draft_gives_the_same_message():
    assert TicketDraft().cancel() == "Ticket draft cancelled. Nothing was created."


# ---------------------------------------------------------------------------
# Exact equivalence with the original behaviour (reference comparison)
# ---------------------------------------------------------------------------

MESSAGES = [
    "EMP622", "emp622 here", ISSUE, "my laptop keeps shutting down!", "Hardware", "hardware please",
    "High", "it is Low", "Critical", f"EMP622 {ISSUE} Hardware High", "yes", "Yes!", "no", "maybe",
    "ok.", "create it", "hello", "",
]

VALUES = {
    "employee_id": ["EMP622", "emp622", "X1", ""],
    "issue_description": [ISSUE, "short", "laptop keeps shutting down"],
    "category": ["Hardware", "hardware", "Fancy", "Network"],
    "priority": ["High", "low", "Urgent", "Critical"],
    "colour": ["red"],
}

REPLIES = ["Reply yes or no.", "Reply yes or no.  \n", "Please review EMP622 above", ""]


def noise_step(rnd):
    kind = rnd.choices(
        ["turn", "save", "summary", "confirm", "cancel", "ensure"],
        weights=[28, 30, 14, 14, 5, 9],
    )[0]
    if kind == "turn":
        return ("turn", rnd.choice(MESSAGES))
    if kind == "save":
        field = rnd.choice(FIELD_NAMES + ["colour"])
        return ("save", field, rnd.choice(VALUES[field]))
    if kind == "ensure":
        return ("ensure", rnd.choice(REPLIES))
    return (kind,)


def random_conversation(rnd, length=60):
    """Realistic blocks (collect fields, show the summary, reply, confirm, cancel)
    mixed with random noise, so conversations reach ticket creation AND the
    refusals. Pure noise almost never builds a valid ticket."""
    steps = []
    while len(steps) < length:
        block = rnd.choices(
            ["collect_all", "collect_one", "summary", "reply_and_confirm", "confirm", "cancel", "ensure", "noise"],
            weights=[22, 10, 18, 22, 6, 4, 6, 12],
        )[0]
        if block == "collect_all":
            steps.append(("turn", rnd.choice([f"EMP622 {ISSUE} Hardware High", f"emp622, {ISSUE}, hardware, high"])))
            order = FIELD_NAMES[:]
            rnd.shuffle(order)
            for field in order:
                steps.append(("save", field, rnd.choice(VALUES[field])))
        elif block == "collect_one":
            steps.append(("turn", rnd.choice(MESSAGES)))
            field = rnd.choice(FIELD_NAMES + ["colour"])
            steps.append(("save", field, rnd.choice(VALUES[field])))
        elif block == "summary":
            steps.append(("summary",))
        elif block == "reply_and_confirm":
            steps.append(("turn", rnd.choice(["yes", "Yes!", "ok.", "create it", "yes please", "no", "maybe", "hello"])))
            steps.append(("confirm",))
        elif block == "confirm":
            steps.append(("confirm",))
        elif block == "cancel":
            steps.append(("cancel",))
        elif block == "ensure":
            steps.append(("ensure", rnd.choice(REPLIES)))
        else:
            steps.append(noise_step(rnd))
    return steps


def outcome_kind(step, result):
    """Which branch of the lifecycle a step reached (used to prove coverage)."""
    kind = step[0]
    if kind == "save":
        if result.startswith("Unknown field"):
            return "save: unknown field"
        if result.startswith("NOT SAVED. The employee did not"):
            return "save: not said by the employee"
        if result.startswith("NOT SAVED."):
            return "save: validator error"
        return "save: all collected" if result.startswith("Saved. All") else "save: progress"
    if kind == "summary":
        return "summary: missing fields" if result.startswith("Cannot") else "summary: shown"
    if kind == "confirm":
        for marker, label in [
            ("some fields are still missing", "confirm: missing fields"),
            ("summary has not been shown", "confirm: no summary"),
            ("wait for the employee's reply", "confirm: same turn"),
            ("not a clear yes", "confirm: not a clear yes"),
            ("Ticket created successfully", "confirm: created"),
        ]:
            if marker in result:
                return label
    if kind == "cancel":
        return "cancel"
    if kind == "ensure":
        return "ensure: appended" if result != step[1] else "ensure: unchanged"
    return "turn"


EXPECTED_BRANCHES = {
    "save: unknown field", "save: not said by the employee", "save: validator error",
    "save: all collected", "save: progress", "summary: missing fields", "summary: shown",
    "confirm: missing fields", "confirm: no summary", "confirm: same turn",
    "confirm: not a clear yes", "confirm: created", "cancel", "ensure: appended", "ensure: unchanged",
}


def run_original(draft, step):
    original = OriginalBehaviour(draft)
    kind = step[0]
    if kind == "turn":
        return original.begin_user_turn(step[1])
    if kind == "save":
        return original.save_ticket_field(step[1], step[2])
    if kind == "summary":
        return original.show_ticket_summary()
    if kind == "confirm":
        return original.confirm_and_create_ticket()
    if kind == "cancel":
        return original.cancel_ticket_draft()
    return original.ensure_summary_shown(step[1])


def run_new(draft, step):
    kind = step[0]
    if kind == "turn":
        return draft.begin_turn(step[1])
    if kind == "save":
        return draft.save_field(step[1], step[2])
    if kind == "summary":
        return draft.show_summary()
    if kind == "confirm":
        return draft.confirm_and_create()
    if kind == "cancel":
        return draft.cancel()
    return draft.ensure_summary_shown(step[1])


def normalised(value):
    return re.sub(r"IT-[0-9A-F]{8}", "IT-<id>", value) if isinstance(value, str) else value


def normalised_tickets(tickets):
    return [{k: v for k, v in t.items() if k not in ("ticket_id", "created_at")} for t in tickets]


def play(runner, steps, tickets_path, monkeypatch):
    monkeypatch.setattr(ticket_agent, "TICKETS_FILE", tickets_path)
    draft = TicketDraft()
    trace = []
    for step in steps:
        result = runner(draft, step)
        trace.append((step, normalised(result), draft_state(draft)))
    tickets = json.loads(tickets_path.read_text(encoding="utf-8")) if tickets_path.exists() else []
    return trace, normalised_tickets(tickets)


def test_new_methods_match_the_original_behaviour_on_random_conversations(tmp_path, monkeypatch):
    branches_reached = set()
    tickets_created = 0

    for seed in range(400):
        rnd = random.Random(2026_000 + seed)
        steps = random_conversation(rnd)

        old_trace, old_tickets = play(run_original, steps, tmp_path / f"old{seed}.json", monkeypatch)
        new_trace, new_tickets = play(run_new, steps, tmp_path / f"new{seed}.json", monkeypatch)

        assert new_trace == old_trace, f"conversation {seed} diverged"
        assert new_tickets == old_tickets, f"conversation {seed} stored different tickets"

        tickets_created += len(new_tickets)
        branches_reached |= {outcome_kind(step, result) for step, result, _ in new_trace if step[0] != "turn"}

    # The comparison only means something if the conversations reach every branch.
    assert tickets_created >= 50                 # 83 with these seeds; margin for other Python versions
    assert branches_reached >= EXPECTED_BRANCHES, EXPECTED_BRANCHES - branches_reached


def test_ensure_summary_shown_matches_the_original_in_every_state(tmp_path, monkeypatch):
    for turn in (1, 2, 3):
        for summary_turn in (None, 1, 2, 3):
            for reply in REPLIES:
                d_old = draft_with(FULL, turn=turn, summary_turn=summary_turn)
                d_new = draft_with(FULL, turn=turn, summary_turn=summary_turn)

                assert d_new.ensure_summary_shown(reply) == OriginalBehaviour(d_old).ensure_summary_shown(reply)


# ---------------------------------------------------------------------------
# YES_WORDS moved: same object, same contents
# ---------------------------------------------------------------------------

def test_yes_words_moved_but_is_the_same_object_everywhere():
    assert coordinator_agent.YES_WORDS is ticket_draft_module.YES_WORDS
    assert YES_WORDS == {
        "yes", "y", "yes please", "confirm", "confirmed",
        "ok", "okay", "sure", "create it", "yes create it",
    }


# ---------------------------------------------------------------------------
# The Coordinator's tools and wrappers delegate to the module-level draft
# ---------------------------------------------------------------------------

def coordinator_tools():
    agent = coordinator_agent.create_coordinator_agent(query_engine=None, llm=MockLLM())
    return {t.metadata.name: t.fn for t in agent.tools}


def set_global(**state):
    g = coordinator_agent.ticket_draft
    g.fields.update({name: None for name in FIELD_NAMES})
    g.fields.update(state.get("fields", {}))
    g.turn = state.get("turn", 0)
    g.last_message = state.get("last_message", "")
    g.summary_turn = state.get("summary_turn")
    return g


SCENARIOS = {
    "save_ticket_field": [
        ({"turn": 1, "last_message": "EMP622"}, ("employee_id", "EMP622")),
        ({"turn": 1, "last_message": "hello"}, ("employee_id", "EMP622")),
        ({"turn": 1, "last_message": "x"}, ("colour", "red")),
        ({"turn": 1, "last_message": "Fancy"}, ("category", "Fancy")),
        ({"turn": 1, "last_message": "EMP622"}, (" employee_id ", "EMP622")),
        ({"turn": 1, "last_message": "EMP622"}, ("Employee_ID", "EMP622")),
    ],
    "show_ticket_summary": [
        ({"fields": FULL, "turn": 2}, ()),
        ({"fields": {"employee_id": "EMP622"}, "turn": 2}, ()),
    ],
    "confirm_and_create_ticket": [
        ({"fields": FULL, "turn": 3, "last_message": "yes", "summary_turn": 2}, ()),
        ({"fields": FULL, "turn": 2, "last_message": "yes", "summary_turn": 2}, ()),
        ({"fields": FULL, "turn": 3, "last_message": "maybe", "summary_turn": 2}, ()),
    ],
    "cancel_ticket_draft": [
        ({"fields": FULL, "turn": 3, "last_message": "no", "summary_turn": 2}, ()),
    ],
}

METHOD_FOR_TOOL = {
    "save_ticket_field": "save_field",
    "show_ticket_summary": "show_summary",
    "confirm_and_create_ticket": "confirm_and_create",
    "cancel_ticket_draft": "cancel",
}


@pytest.mark.parametrize(
    "tool_name, state, args",
    [(name, state, args) for name, cases in SCENARIOS.items() for state, args in cases],
)
def test_each_tool_returns_what_the_method_returns_and_changes_the_global_draft_the_same_way(
    tool_name, state, args, tmp_path, monkeypatch
):
    tools = coordinator_tools()

    monkeypatch.setattr(ticket_agent, "TICKETS_FILE", tmp_path / "method.json")
    mirror = draft_with(state.get("fields"), state.get("turn", 0), state.get("last_message", ""),
                        state.get("summary_turn"))
    expected = normalised(getattr(mirror, METHOD_FOR_TOOL[tool_name])(*args))
    expected_tickets = normalised_tickets(stored_tickets())

    monkeypatch.setattr(ticket_agent, "TICKETS_FILE", tmp_path / "tool.json")
    set_global(**state)
    actual = normalised(tools[tool_name](*args))

    assert actual == expected
    assert global_state() == draft_state(mirror)
    assert normalised_tickets(stored_tickets()) == expected_tickets


def test_the_wrappers_act_on_the_module_level_draft_like_the_methods_do():
    g = set_global(fields=FULL, turn=4, summary_turn=4)
    mirror = draft_with(FULL, turn=4, summary_turn=4)

    assert coordinator_agent.begin_user_turn("hello") is None
    mirror.begin_turn("hello")
    assert global_state() == draft_state(mirror)

    g.summary_turn = mirror.summary_turn = g.turn
    assert coordinator_agent.ensure_summary_shown("Reply yes or no.") == mirror.ensure_summary_shown(
        "Reply yes or no."
    )


# ---------------------------------------------------------------------------
# Two different safety properties, tested separately
# ---------------------------------------------------------------------------
# (1) A ticket is never created by accident.
# (2) The module-level draft is never modified unintentionally.

def test_a_private_draft_creates_no_ticket_when_its_turn_was_tracked_on_the_wrong_draft():
    """Property 1. The employee's "yes" is registered through the GLOBAL wrapper,
    so the private draft never saw it and must refuse."""
    private = draft_with(FULL, turn=1, last_message=ticket_draft_module.TicketDraft().last_message)
    assert private.show_summary().startswith("Show this summary")

    coordinator_agent.begin_user_turn("yes")             # wrong draft: this is the global one
    result = private.confirm_and_create()

    assert result == "Cannot create ticket: wait for the employee's reply to the summary."
    assert stored_tickets() == []


def test_the_same_private_draft_does_create_a_ticket_when_it_tracks_its_own_turn():
    private = draft_with(FULL, turn=1)
    private.show_summary()

    private.begin_turn("yes")                            # the draft's own turn tracking
    result = private.confirm_and_create()

    assert result.startswith("Ticket created successfully.")
    assert len(stored_tickets()) == 1


def test_no_private_draft_method_modifies_the_module_level_draft():
    """Property 2, first half: methods on a private draft leave the global one alone."""
    before = global_state()
    private = TicketDraft()

    private.begin_turn("EMP622 " + ISSUE + " Hardware High")
    for name, value in FULL.items():
        private.save_field(name, value)
    private.show_summary()
    private.ensure_summary_shown("Reply yes or no.")
    private.begin_turn("yes")
    private.confirm_and_create()
    private.cancel()

    assert global_state() == before
    assert len(stored_tickets()) == 1                    # the one ticket the private draft created


def test_the_global_wrappers_never_touch_a_private_draft():
    """Property 2, second half."""
    private = draft_with(FULL, turn=3, last_message="private message", summary_turn=3)
    before = draft_state(private)

    coordinator_agent.begin_user_turn("something else")
    coordinator_agent.ensure_summary_shown("Reply yes or no.")

    assert draft_state(private) == before


def test_known_hazard_the_global_wrapper_changes_the_global_draft_even_though_no_ticket_is_created():
    """Pinned on purpose. This documents the hazard that remains until a
    Coordinator can be given its own draft: calling the GLOBAL wrapper in a
    flow that belongs to a private draft prevents ticket creation (property 1
    holds) but still mutates the global draft (property 2 does NOT hold for
    the wrappers). The autouse fixture restores the global draft afterwards."""
    private = draft_with(FULL, turn=1)
    private.show_summary()
    before = global_state()

    coordinator_agent.begin_user_turn("yes")             # mistakenly addressed to the global draft

    assert private.confirm_and_create() == (
        "Cannot create ticket: wait for the employee's reply to the summary."
    )
    assert stored_tickets() == []                        # property 1 holds
    assert global_state() != before                      # property 2 is violated by the wrapper
    assert coordinator_agent.ticket_draft.turn == before[2] + 1
    assert coordinator_agent.ticket_draft.last_message == "yes"
