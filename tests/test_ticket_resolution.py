"""Resolution lifecycle.

    Open -> In Progress -> Resolved     technician (resolution details required)
    Resolved -> Closed                  employee confirms the fix
    Resolved -> In Progress             employee rejects the fix

The technician can never close a ticket. Only the ticket's own employee can
confirm or reject a resolution. Tickets created before resolution details
existed must keep working.

Safety: every test uses a temporary tickets file; the real data/tickets.json
is never touched (a module-level check proves it).
"""

import builtins
import json
from pathlib import Path

import pytest

import src.agents.ticket_agent as ta
import update_ticket

REAL_TICKETS_FILE = ta.TICKETS_FILE

RESOLUTION = {
    "diagnosis": "Faulty router firmware",
    "actions": "Updated the firmware and restarted the router",
    "resolution": "Wi-Fi is stable again",
}
NEW_RESOLUTION = {
    "diagnosis": "",
    "actions": "Replaced the network cable",
    "resolution": "Connection is stable on the new cable",
}
EMPLOYEE = "EMP622"
NOT_THE_OWNER = "EMP999"
MISMATCH = "That employee ID does not match this ticket."


def _fingerprint(path):
    return (path.exists(), path.read_bytes() if path.exists() else None)


@pytest.fixture(scope="module", autouse=True)
def real_tickets_file_is_untouched():
    before = _fingerprint(REAL_TICKETS_FILE)
    yield
    assert _fingerprint(REAL_TICKETS_FILE) == before, "data/tickets.json was modified"


@pytest.fixture(autouse=True)
def temporary_storage(tickets_file):
    assert ta.TICKETS_FILE != REAL_TICKETS_FILE
    yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ticket(status="Open", employee_id=EMPLOYEE, legacy=False):
    """Create a ticket and bring it to `status` the legitimate way."""
    ticket_id = ta.create_ticket(
        employee_id, "My laptop keeps shutting down", "Hardware", "High"
    )["ticket_id"]

    steps = {"Open": [], "In Progress": ["In Progress"],
             "Resolved": ["In Progress", "Resolved"],
             "Closed": ["In Progress", "Resolved", "Closed"]}[status]

    for step in steps:
        if step == "Closed":
            ta.confirm_resolution(ticket_id, employee_id)
        else:
            ta.update_ticket_status(ticket_id, step, RESOLUTION)

    if legacy:  # an old ticket: no resolution fields at all
        tickets = ta.load_tickets()
        for key in ("resolution", "previous_resolutions", "closed_at"):
            tickets[0].pop(key, None)
        ta.save_tickets(tickets)

    return ticket_id


def stored(tickets_file):
    return json.loads(tickets_file.read_text(encoding="utf-8"))


def snapshot(tickets_file):
    return tickets_file.read_bytes()


def type_these(monkeypatch, *answers):
    """Replace the keyboard. An unexpected extra prompt fails the test."""
    remaining = iter(answers)
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        try:
            return next(remaining)
        except StopIteration:
            raise AssertionError(f"unexpected prompt: {prompt!r}")

    monkeypatch.setattr(builtins, "input", fake_input)
    return prompts


# ---------------------------------------------------------------------------
# 1. The technician must record resolution details before Resolved
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("details", [
    None,
    {},
    "fixed it",
    {"diagnosis": "Bad cable"},
    {"actions": "Replaced the cable"},
    {"resolution": "Works now"},
    {"actions": "   ", "resolution": "Works now"},
    {"actions": "Replaced the cable", "resolution": ""},
])
def test_resolved_is_refused_without_the_required_details(details, tickets_file):
    ticket_id = make_ticket("In Progress")
    before = snapshot(tickets_file)

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved", details)

    assert ticket is None
    assert error == (
        "Record the resolution details before marking a ticket Resolved: "
        "the actions taken and the final resolution are required."
    )
    assert snapshot(tickets_file) == before          # still In Progress, nothing stored
    assert stored(tickets_file)[0]["status"] == "In Progress"


def test_resolved_stores_the_trimmed_details_and_a_timestamp(tickets_file):
    ticket_id = make_ticket("In Progress")

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved", {
        "diagnosis": "  Faulty firmware ", "actions": " Updated it ", "resolution": " Fixed ",
    })

    assert error is None and ticket["status"] == "Resolved"
    saved = stored(tickets_file)[0]["resolution"]
    assert (saved["diagnosis"], saved["actions"], saved["resolution"]) == (
        "Faulty firmware", "Updated it", "Fixed",
    )
    assert saved["resolved_at"]


def test_the_diagnosis_is_optional(tickets_file):
    ticket_id = make_ticket("In Progress")

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved", NEW_RESOLUTION)

    assert error is None
    assert stored(tickets_file)[0]["resolution"]["diagnosis"] == ""


def test_details_are_only_stored_when_moving_to_resolved(tickets_file):
    ticket_id = make_ticket("Open")

    ta.update_ticket_status(ticket_id, "In Progress", RESOLUTION)

    assert "resolution" not in stored(tickets_file)[0]


def test_an_open_ticket_cannot_jump_to_resolved_even_with_details(tickets_file):
    ticket_id = make_ticket("Open")
    before = snapshot(tickets_file)

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved", RESOLUTION)

    assert ticket is None and "from Open to Resolved" in error
    assert snapshot(tickets_file) == before


# ---------------------------------------------------------------------------
# 2. The technician can never close (or reopen a Resolved ticket)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["Open", "In Progress"])
def test_the_technician_cannot_close_a_ticket_from_an_earlier_status(status, tickets_file):
    ticket_id = make_ticket(status)
    before = snapshot(tickets_file)

    ticket, error = ta.update_ticket_status(ticket_id, "Closed", RESOLUTION)

    assert ticket is None and "to Closed" in error
    assert snapshot(tickets_file) == before


@pytest.mark.parametrize("target", ["Closed", "In Progress", "Open"])
def test_the_technician_cannot_move_a_resolved_ticket_at_all(target, tickets_file):
    ticket_id = make_ticket("Resolved")
    before = snapshot(tickets_file)

    ticket, error = ta.update_ticket_status(ticket_id, target, RESOLUTION)

    assert ticket is None
    assert error == (
        f"Cannot change ticket {ticket_id} from Resolved to {target}. "
        "Only the employee can close or reopen a resolved ticket, by reviewing the resolution."
    )
    assert snapshot(tickets_file) == before


# ---------------------------------------------------------------------------
# 3. The employee confirms -> Closed
# ---------------------------------------------------------------------------

def test_confirming_closes_the_ticket_and_keeps_the_resolution(tickets_file):
    other_id = make_ticket("Open", employee_id="EMP111")
    ticket_id = make_ticket("Resolved")
    other_before = [t for t in stored(tickets_file) if t["ticket_id"] == other_id]

    ticket, error = ta.confirm_resolution(ticket_id, EMPLOYEE.lower())   # case-insensitive

    assert error is None and ticket["status"] == "Closed"
    saved = next(t for t in stored(tickets_file) if t["ticket_id"] == ticket_id)
    assert saved["status"] == "Closed" and saved["closed_at"]
    assert saved["resolution"]["resolution"] == RESOLUTION["resolution"]
    assert [t for t in stored(tickets_file) if t["ticket_id"] == other_id] == other_before


@pytest.mark.parametrize("who", [NOT_THE_OWNER, "X12", "", None, "EMP6221"])
def test_the_wrong_employee_cannot_confirm_or_reject(who, tickets_file):
    ticket_id = make_ticket("Resolved")
    before = snapshot(tickets_file)

    assert ta.confirm_resolution(ticket_id, who) == (None, MISMATCH)
    assert ta.reject_resolution(ticket_id, who) == (None, MISMATCH)
    assert snapshot(tickets_file) == before


@pytest.mark.parametrize("status", ["Open", "In Progress", "Closed"])
def test_only_a_resolved_ticket_can_be_reviewed(status, tickets_file):
    ticket_id = make_ticket(status)
    before = snapshot(tickets_file)
    message = (
        f"Ticket {ticket_id} is not waiting for your review (its status is {status})."
    )

    assert ta.confirm_resolution(ticket_id, EMPLOYEE) == (None, message)
    assert ta.reject_resolution(ticket_id, EMPLOYEE) == (None, message)
    assert snapshot(tickets_file) == before


def test_an_unknown_ticket_cannot_be_reviewed(tickets_file):
    assert ta.confirm_resolution("IT-00000000", EMPLOYEE) == (
        None, "No ticket was found with ID IT-00000000.",
    )
    assert ta.reject_resolution(None, EMPLOYEE)[0] is None


# ---------------------------------------------------------------------------
# 4. The employee rejects -> back to In Progress
# ---------------------------------------------------------------------------

def test_rejecting_returns_the_ticket_to_in_progress_and_keeps_the_history(tickets_file):
    ticket_id = make_ticket("Resolved")

    ticket, error = ta.reject_resolution(ticket_id, EMPLOYEE)

    assert error is None and ticket["status"] == "In Progress"
    saved = stored(tickets_file)[0]
    assert saved["status"] == "In Progress"
    assert "resolution" not in saved and "closed_at" not in saved
    assert [r["actions"] for r in saved["previous_resolutions"]] == [RESOLUTION["actions"]]


def test_after_a_rejection_the_technician_must_record_a_new_resolution(tickets_file):
    ticket_id = make_ticket("Resolved")
    ta.reject_resolution(ticket_id, EMPLOYEE)

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved")        # no new details
    assert ticket is None and "Record the resolution details" in error

    ticket, error = ta.update_ticket_status(ticket_id, "Resolved", NEW_RESOLUTION)
    assert error is None
    saved = stored(tickets_file)[0]
    assert saved["resolution"]["actions"] == NEW_RESOLUTION["actions"]
    assert len(saved["previous_resolutions"]) == 1


def test_a_second_rejection_adds_to_the_history(tickets_file):
    ticket_id = make_ticket("Resolved")
    ta.reject_resolution(ticket_id, EMPLOYEE)
    ta.update_ticket_status(ticket_id, "Resolved", NEW_RESOLUTION)

    ta.reject_resolution(ticket_id, EMPLOYEE)

    history = stored(tickets_file)[0]["previous_resolutions"]
    assert [r["actions"] for r in history] == [RESOLUTION["actions"], NEW_RESOLUTION["actions"]]


# ---------------------------------------------------------------------------
# 5. Tickets from before this feature keep working
# ---------------------------------------------------------------------------

def test_a_resolved_legacy_ticket_without_details_can_be_confirmed_or_rejected(tickets_file):
    ticket_id = make_ticket("Resolved", legacy=True)
    assert "resolution" not in stored(tickets_file)[0]

    assert ta.reject_resolution(ticket_id, EMPLOYEE)[1] is None
    assert "previous_resolutions" not in stored(tickets_file)[0]

    ta.update_ticket_status(ticket_id, "Resolved", RESOLUTION)
    ta.reject_resolution(ticket_id, EMPLOYEE)
    ta.update_ticket_status(ticket_id, "Resolved", RESOLUTION)
    assert ta.confirm_resolution(ticket_id, EMPLOYEE)[0]["status"] == "Closed"


def test_a_legacy_open_ticket_still_looks_up_and_moves_forward(tickets_file):
    ticket_id = make_ticket("Open", legacy=True)

    assert ta.get_ticket_status(ticket_id)["status"] == "Open"
    assert ta.update_ticket_status(ticket_id, "In Progress")[1] is None


# ---------------------------------------------------------------------------
# 6. The whole journey
# ---------------------------------------------------------------------------

def test_the_whole_lifecycle_with_a_rejected_resolution(tickets_file):
    ticket_id = ta.create_ticket(EMPLOYEE, "Wi-Fi keeps dropping", "Network", "High")["ticket_id"]
    seen = []

    def status():
        seen.append(stored(tickets_file)[0]["status"])

    status()
    ta.update_ticket_status(ticket_id, "In Progress");                 status()
    ta.update_ticket_status(ticket_id, "Resolved", RESOLUTION);        status()
    ta.reject_resolution(ticket_id, EMPLOYEE);                         status()
    ta.update_ticket_status(ticket_id, "Resolved", NEW_RESOLUTION);    status()
    ta.confirm_resolution(ticket_id, EMPLOYEE);                        status()

    assert seen == ["Open", "In Progress", "Resolved", "In Progress", "Resolved", "Closed"]
    assert ta.update_ticket_status(ticket_id, "In Progress")[0] is None   # Closed is final
    assert len(stored(tickets_file)) == 1


# ---------------------------------------------------------------------------
# 7. The employee's side: Ticket Agent -> "Check ticket status"
# ---------------------------------------------------------------------------

def test_the_employee_reviews_the_resolution_and_confirms(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved")
    type_these(monkeypatch, ticket_id, "yes", EMPLOYEE.lower())

    ta.handle_ticket_status()

    shown = capsys.readouterr().out
    assert "Resolution recorded by IT:" in shown
    assert RESOLUTION["diagnosis"] in shown
    assert RESOLUTION["actions"] in shown
    assert RESOLUTION["resolution"] in shown
    assert f"Ticket {ticket_id} is now Closed." in shown
    assert stored(tickets_file)[0]["status"] == "Closed"


def test_the_employee_rejects_the_resolution(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved")
    type_these(monkeypatch, ticket_id, "NO", EMPLOYEE)

    ta.handle_ticket_status()

    assert f"Ticket {ticket_id} is back In Progress." in capsys.readouterr().out
    assert stored(tickets_file)[0]["status"] == "In Progress"


def test_a_wrong_employee_id_in_the_menu_changes_nothing(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved")
    before = snapshot(tickets_file)
    type_these(monkeypatch, ticket_id, "yes", NOT_THE_OWNER)

    ta.handle_ticket_status()

    assert MISMATCH in capsys.readouterr().out
    assert snapshot(tickets_file) == before


@pytest.mark.parametrize("typed", [("back",), ("yes", "back")])
def test_leaving_the_review_early_changes_nothing(typed, tickets_file, monkeypatch):
    ticket_id = make_ticket("Resolved")
    before = snapshot(tickets_file)
    type_these(monkeypatch, ticket_id, *typed)

    ta.handle_ticket_status()

    assert snapshot(tickets_file) == before


def test_an_invalid_answer_is_asked_again(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved")
    prompts = type_these(monkeypatch, ticket_id, "maybe", "yes", EMPLOYEE)

    ta.handle_ticket_status()

    assert "Please type yes or no." in capsys.readouterr().out
    assert sum("Is your issue fixed?" in p for p in prompts) == 2
    assert stored(tickets_file)[0]["status"] == "Closed"


@pytest.mark.parametrize("status", ["Open", "In Progress", "Closed"])
def test_only_a_resolved_ticket_asks_the_employee_anything(status, tickets_file, monkeypatch):
    ticket_id = make_ticket(status)
    before = snapshot(tickets_file)
    type_these(monkeypatch, ticket_id)          # the ticket ID only; any extra prompt fails

    ta.handle_ticket_status()

    assert snapshot(tickets_file) == before


def test_the_employee_menu_has_no_way_to_mark_a_ticket_resolved(tickets_file, monkeypatch):
    ticket_id = make_ticket("In Progress")
    before = snapshot(tickets_file)
    type_these(monkeypatch, ticket_id)

    ta.handle_ticket_status()

    assert snapshot(tickets_file) == before
    assert stored(tickets_file)[0]["status"] == "In Progress"


def test_a_legacy_resolved_ticket_can_still_be_reviewed_in_the_menu(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved", legacy=True)
    type_these(monkeypatch, ticket_id, "yes", EMPLOYEE)

    ta.handle_ticket_status()

    assert "No resolution details were recorded" in capsys.readouterr().out
    assert stored(tickets_file)[0]["status"] == "Closed"


# ---------------------------------------------------------------------------
# 8. The technician's side: update_ticket.py
# ---------------------------------------------------------------------------

def test_the_script_asks_for_the_details_before_resolving(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("In Progress")
    prompts = type_these(monkeypatch, "Bad firmware", "Updated it", "Works now")

    assert update_ticket.main([ticket_id, "Resolved"]) == 0

    assert len(prompts) == 3
    assert capsys.readouterr().out.endswith(f"Ticket {ticket_id}: In Progress -> Resolved\n")
    saved = stored(tickets_file)[0]["resolution"]
    assert (saved["diagnosis"], saved["actions"], saved["resolution"]) == (
        "Bad firmware", "Updated it", "Works now",
    )


def test_the_script_refuses_blank_required_details(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("In Progress")
    before = snapshot(tickets_file)
    type_these(monkeypatch, "", "", "")

    assert update_ticket.main([ticket_id, "Resolved"]) == 1

    assert "Record the resolution details" in capsys.readouterr().out
    assert snapshot(tickets_file) == before


def test_the_script_does_not_ask_when_the_ticket_cannot_be_resolved_yet(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Open")
    type_these(monkeypatch)                      # no answers: any prompt fails

    assert update_ticket.main([ticket_id, "Resolved"]) == 1
    assert "from Open to Resolved" in capsys.readouterr().out


def test_the_script_cannot_close_a_resolved_ticket(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket("Resolved")
    before = snapshot(tickets_file)
    type_these(monkeypatch)

    assert update_ticket.main([ticket_id, "Closed"]) == 1

    assert "Only the employee can close or reopen" in capsys.readouterr().out
    assert snapshot(tickets_file) == before
