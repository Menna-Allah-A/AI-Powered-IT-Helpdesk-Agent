import pytest

import src.agents.ticket_agent as ta


@pytest.mark.parametrize("value, expected", [
    ("EMP622", "EMP622"),
    ("emp622", "EMP622"),
    ("  EMP001 ", "EMP001"),
    ("EMP123456", "EMP123456"),
])
def test_employee_id_valid(value, expected):
    assert ta.validate_employee_id(value) == (expected, None)


@pytest.mark.parametrize("value", ["X12", "EMP12", "EMP1234567", "EMP", "622", "EMPABC"])
def test_employee_id_invalid(value):
    clean, error = ta.validate_employee_id(value)
    assert clean is None and error


@pytest.mark.parametrize("length, ok", [(9, False), (10, True), (500, True), (501, False)])
def test_description_length_limits(length, ok):
    clean, error = ta.validate_issue_description("x" * length)
    assert (clean is not None) == ok
    assert (error is None) == ok


def test_category_is_case_insensitive_and_strict():
    assert ta.validate_category("hardware") == ("Hardware", None)
    assert ta.validate_category("HHardware")[0] is None
    assert ta.validate_category("")[0] is None


def test_priority_is_case_insensitive_and_strict():
    assert ta.validate_priority("high") == ("High", None)
    assert ta.validate_priority("urgent")[0] is None


def test_create_ticket_is_saved_with_unique_ids(tickets_file):
    first = ta.create_ticket("EMP001", "Cannot connect to Wi-Fi", "Network", "High")
    second = ta.create_ticket("EMP002", "Laptop keeps shutting down", "Hardware", "Low")

    assert first["ticket_id"] != second["ticket_id"]
    assert first["ticket_id"].startswith("IT-")
    assert [t["ticket_id"] for t in ta.load_tickets()] == [
        first["ticket_id"], second["ticket_id"]
    ]


def test_get_ticket_status(tickets_file):
    ticket = ta.create_ticket("EMP001", "Cannot connect to Wi-Fi", "Network", "High")

    assert ta.get_ticket_status(ticket["ticket_id"])["status"] == "Open"
    assert ta.get_ticket_status("IT-DOESNOTEXIST") is None
