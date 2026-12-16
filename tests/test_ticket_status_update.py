"""Ticket status updates (a technician action) and their visibility to employees.

A ticket starts as Open. A technician moves it along with update_ticket_status
(or the update_ticket.py script):

    Open -> In Progress -> Resolved   (a technician, with resolution details)
    Resolved -> Closed or back to In Progress   (the employee, see test_ticket_resolution.py)

Employees never change statuses. They see the current status through the
existing lookups, which these tests also check.
"""

import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from llama_index.core.llms import MockLLM

import src.agents.ticket_agent as ta
import update_ticket
from src.agents.coordinator_agent import create_coordinator_agent
from src.tools.tickets import get_ticket_status_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALLOWED = [
    ("Open", "In Progress"),
    ("In Progress", "Resolved"),
]
RESOLUTION = {
    "diagnosis": "Faulty router firmware",
    "actions": "Updated the firmware and restarted the router",
    "resolution": "Wi-Fi is stable again",
}
NOT_ALLOWED = [
    (a, b) for a, b in itertools.product(ta.VALID_STATUSES, repeat=2) if (a, b) not in ALLOWED
]


def make_ticket(status="Open", employee_id="EMP622"):
    """Create a ticket and put it in the given status without going through the update."""
    ticket = ta.create_ticket(employee_id, "My Wi-Fi keeps disconnecting every few minutes", "Network", "High")
    if status != "Open":
        tickets = ta.load_tickets()
        tickets[-1]["status"] = status
        ta.save_tickets(tickets)
    return ticket["ticket_id"]


def stored(tickets_file):
    return json.loads(tickets_file.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------

def test_the_statuses_and_transitions_are_exactly_these():
    assert ta.VALID_STATUSES == ["Open", "In Progress", "Resolved", "Closed"]
    assert ta.STATUS_TRANSITIONS == {
        "Open": ["In Progress"],
        "In Progress": ["Resolved"],
        "Resolved": [],
        "Closed": [],
    }


@pytest.mark.parametrize("current, new", ALLOWED, ids=[f"{a} -> {b}" for a, b in ALLOWED])
def test_every_allowed_transition_works(tickets_file, current, new):
    ticket_id = make_ticket(current)

    ticket, error = ta.update_ticket_status(ticket_id, new, RESOLUTION)

    assert error is None
    assert ticket["status"] == new
    assert stored(tickets_file)[0]["status"] == new


def test_the_technicians_part_of_the_lifecycle(tickets_file):
    ticket_id = make_ticket()

    for status in ["In Progress", "Resolved"]:
        ticket, error = ta.update_ticket_status(ticket_id, status, RESOLUTION)
        assert (error, ticket["status"]) == (None, status)


@pytest.mark.parametrize("current, new", NOT_ALLOWED, ids=[f"{a} -> {b}" for a, b in NOT_ALLOWED])
def test_every_other_transition_is_refused_and_changes_nothing(tickets_file, current, new):
    ticket_id = make_ticket(current)
    before = tickets_file.read_bytes()

    ticket, error = ta.update_ticket_status(ticket_id, new)

    assert ticket is None and error
    assert tickets_file.read_bytes() == before


def test_refusal_messages_tell_the_technician_what_is_possible(tickets_file):
    open_id = make_ticket("Open")
    resolved_id = make_ticket("Resolved")
    progress_id = make_ticket("In Progress")
    closed_id = make_ticket("Closed")

    assert ta.update_ticket_status(open_id, "Resolved")[1] == (
        f"Cannot change ticket {open_id} from Open to Resolved. Allowed next status: In Progress."
    )
    assert ta.update_ticket_status(resolved_id, "Open")[1] == (
        f"Cannot change ticket {resolved_id} from Resolved to Open. "
        "Only the employee can close or reopen a resolved ticket, by reviewing the resolution."
    )
    assert ta.update_ticket_status(closed_id, "Open")[1] == (
        f"Cannot change ticket {closed_id} from Closed to Open. A closed ticket cannot be changed."
    )
    assert ta.update_ticket_status(progress_id, "In Progress")[1] == (
        f"Ticket {progress_id} is already In Progress."
    )


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["", "   ", "done", "In-Progress", "inprogress", "Reopened", None])
def test_invalid_status_values_are_refused(tickets_file, value):
    ticket_id = make_ticket()
    before = tickets_file.read_bytes()

    assert ta.update_ticket_status(ticket_id, value) == (
        None, "Invalid status. Choose one of: Open, In Progress, Resolved, Closed."
    )
    assert tickets_file.read_bytes() == before


def test_an_unknown_ticket_is_refused(tickets_file):
    make_ticket()

    assert ta.update_ticket_status("IT-00000000", "In Progress") == (
        None, "No ticket was found with ID IT-00000000."
    )
    assert ta.update_ticket_status("  it-00000000 ", "In Progress")[1] == (
        "No ticket was found with ID it-00000000."
    )


def test_an_update_with_no_tickets_file_is_refused(tickets_file):
    assert not tickets_file.exists()

    assert ta.update_ticket_status("IT-00000000", "In Progress")[1] == (
        "No ticket was found with ID IT-00000000."
    )


def test_status_and_ticket_id_ignore_letter_case_and_surrounding_spaces(tickets_file):
    ticket_id = make_ticket()

    ticket, error = ta.update_ticket_status(f"  {ticket_id.lower()} ", "  in PROGRESS ")

    assert error is None
    assert ticket["status"] == "In Progress"             # stored in its canonical spelling
    assert ticket["ticket_id"] == ticket_id


# ---------------------------------------------------------------------------
# Existing data stays safe
# ---------------------------------------------------------------------------

def test_an_update_changes_only_that_tickets_status_and_adds_updated_at(tickets_file):
    first = make_ticket(employee_id="EMP001")
    second = make_ticket(employee_id="EMP002")
    before = stored(tickets_file)

    ta.update_ticket_status(second, "In Progress")

    after = stored(tickets_file)
    assert after[0] == before[0]                          # the other ticket is untouched
    changed = {k: v for k, v in after[1].items() if k not in ("status", "updated_at")}
    assert changed == {k: v for k, v in before[1].items() if k != "status"}
    assert after[1]["status"] == "In Progress"
    assert datetime.fromisoformat(after[1]["updated_at"]) >= datetime.fromisoformat(after[1]["created_at"])
    assert [t["ticket_id"] for t in after] == [first, second]


def test_a_refused_update_does_not_add_updated_at(tickets_file):
    ticket_id = make_ticket()

    ta.update_ticket_status(ticket_id, "Closed")

    assert "updated_at" not in stored(tickets_file)[0]


@pytest.mark.parametrize("bad_status", ["Pending", "open ", None, ""])
def test_a_ticket_with_an_unrecognised_stored_status_is_refused_not_crashed(tickets_file, bad_status):
    ticket_id = make_ticket()
    tickets = ta.load_tickets()
    if bad_status is None:
        del tickets[0]["status"]
    else:
        tickets[0]["status"] = bad_status
    ta.save_tickets(tickets)
    before = tickets_file.read_bytes()

    ticket, error = ta.update_ticket_status(ticket_id, "In Progress")

    assert ticket is None and "unrecognised status" in error
    assert tickets_file.read_bytes() == before


def test_creating_a_ticket_is_unchanged(tickets_file):
    ticket = ta.create_ticket("EMP001", "Cannot connect to Wi-Fi", "Network", "High")

    assert list(ticket) == [
        "ticket_id", "employee_id", "issue_description", "category", "priority", "status", "created_at",
    ]
    assert ticket["status"] == "Open"
    assert "updated_at" not in ticket


# ---------------------------------------------------------------------------
# Employees see the update immediately, through the existing lookups
# ---------------------------------------------------------------------------

def test_the_coordinators_status_text_shows_the_new_status(tickets_file):
    ticket_id = make_ticket()
    assert get_ticket_status_text(ticket_id).endswith("Status: Open")

    ta.update_ticket_status(ticket_id, "In Progress")

    assert get_ticket_status_text(ticket_id) == (
        f"Ticket ID: {ticket_id}\n"
        "Employee ID: EMP622\n"
        "Issue: My Wi-Fi keeps disconnecting every few minutes\n"
        "Category: Network\n"
        "Priority: High\n"
        "Status: In Progress"
    )


def test_the_coordinators_check_ticket_status_tool_shows_the_new_status(tickets_file):
    ticket_id = make_ticket()
    agent = create_coordinator_agent(query_engine=None, llm=MockLLM())
    check = next(t.fn for t in agent.tools if t.metadata.name == "check_ticket_status")

    ta.update_ticket_status(ticket_id, "In Progress")
    ta.update_ticket_status(ticket_id, "Resolved", RESOLUTION)

    assert check(ticket_id).endswith("Status: Resolved")


def test_the_ticket_agent_menu_lookup_shows_the_new_status(tickets_file, monkeypatch, capsys):
    ticket_id = make_ticket()
    ta.update_ticket_status(ticket_id, "In Progress")
    monkeypatch.setattr("builtins.input", lambda prompt="": ticket_id)

    ta.handle_ticket_status()

    shown = capsys.readouterr().out
    assert '"status": "In Progress"' in shown
    assert f'"ticket_id": "{ticket_id}"' in shown


# ---------------------------------------------------------------------------
# The technician script
# ---------------------------------------------------------------------------

def test_the_script_updates_a_ticket_and_reports_the_change(tickets_file, capsys):
    ticket_id = make_ticket()

    assert update_ticket.main([ticket_id, "In Progress"]) == 0

    assert capsys.readouterr().out == f"Ticket {ticket_id}: Open -> In Progress\n"
    assert stored(tickets_file)[0]["status"] == "In Progress"


def test_the_script_reports_errors_with_exit_code_1(tickets_file, capsys):
    ticket_id = make_ticket()

    assert update_ticket.main([ticket_id, "Closed"]) == 1
    assert capsys.readouterr().out == (
        f"Error: Cannot change ticket {ticket_id} from Open to Closed. Allowed next status: In Progress.\n"
    )
    assert update_ticket.main(["IT-00000000", "In Progress"]) == 1
    assert update_ticket.main([ticket_id, "done"]) == 1
    assert stored(tickets_file)[0]["status"] == "Open"


@pytest.mark.parametrize("args", [[], ["IT-12345678"], ["IT-12345678", "Closed", "extra"]])
def test_the_script_shows_usage_with_exit_code_2_for_the_wrong_number_of_arguments(args, capsys):
    assert update_ticket.main(args) == 2
    assert "Usage" in capsys.readouterr().out


def test_the_script_works_as_a_real_command_in_the_project_folder(tmp_path):
    (tmp_path / "data").mkdir()
    ticket = {
        "ticket_id": "IT-8F031751", "employee_id": "EMP622",
        "issue_description": "My Wi-Fi keeps disconnecting", "category": "Network",
        "priority": "High", "status": "Open", "created_at": "2026-01-01T00:00:00+00:00",
    }
    (tmp_path / "data" / "tickets.json").write_text(json.dumps([ticket]), encoding="utf-8")

    def run(*args):
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "update_ticket.py"), *args],
            cwd=tmp_path, capture_output=True, text=True,
        )

    ok = run("IT-8F031751", "In Progress")
    bad = run("IT-8F031751", "Open")

    assert (ok.returncode, ok.stdout.strip()) == (0, "Ticket IT-8F031751: Open -> In Progress")
    assert bad.returncode == 1 and bad.stdout.startswith("Error: Cannot change ticket IT-8F031751")
    assert run().returncode == 2
    saved = json.loads((tmp_path / "data" / "tickets.json").read_text(encoding="utf-8"))
    assert saved[0]["status"] == "In Progress"
