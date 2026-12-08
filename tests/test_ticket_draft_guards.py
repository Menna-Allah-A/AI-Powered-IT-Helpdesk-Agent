"""The safeguards that sit between the LLM and ticket creation.

Each test simulates what the model might try to do wrong.
"""

import src.agents.ticket_agent as ta
import src.agents.coordinator_agent as ca


def fill_draft(tools, say):
    """Collect all four fields the correct way, one employee message each."""
    say("EMP622")
    tools["save_ticket_field"]("employee_id", "EMP622")
    say("My laptop keeps shutting down")
    tools["save_ticket_field"]("issue_description", "My laptop keeps shutting down")
    say("Hardware")
    tools["save_ticket_field"]("category", "Hardware")
    say("High")
    return tools["save_ticket_field"]("priority", "High")


# ---------- the model must not invent or alter values ----------

def test_invented_priority_is_refused(tools, say, draft):
    say("Hardware")
    result = tools["save_ticket_field"]("priority", "High")

    assert result.startswith("NOT SAVED")
    assert draft.fields["priority"] is None


def test_invented_description_is_refused(tools, say, draft):
    say("EMP622")
    result = tools["save_ticket_field"]("issue_description", "Laptop will not turn on at all")

    assert result.startswith("NOT SAVED")
    assert draft.fields["issue_description"] is None


def test_typo_is_not_silently_corrected(tools, say, draft):
    say("HHardware")
    result = tools["save_ticket_field"]("category", "Hardware")

    assert result.startswith("NOT SAVED")
    assert draft.fields["category"] is None


def test_invalid_values_are_refused_even_if_typed(tools, say, draft):
    say("X12")
    assert tools["save_ticket_field"]("employee_id", "X12").startswith("NOT SAVED")
    say("urgent")
    assert tools["save_ticket_field"]("priority", "urgent").startswith("NOT SAVED")


def test_employee_id_is_normalized(tools, say, draft):
    say("emp622")
    tools["save_ticket_field"]("employee_id", "EMP622")

    assert draft.fields["employee_id"] == "EMP622"


def test_unknown_field_name_is_refused(tools, say):
    say("whatever")
    assert tools["save_ticket_field"]("password", "x").startswith("Unknown field")


# ---------- summary and confirmation ----------

def test_summary_needs_all_fields(tools, say):
    say("hello")
    assert tools["show_ticket_summary"]().startswith("Cannot show summary")


def test_cannot_create_without_summary(tools, say, tickets_file):
    fill_draft(tools, say)
    say("yes")

    assert "summary has not been shown" in tools["confirm_and_create_ticket"]()
    assert ta.load_tickets() == []


def test_cannot_create_in_the_same_turn_as_the_summary(tools, say, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()

    assert "wait for the employee" in tools["confirm_and_create_ticket"]()
    assert ta.load_tickets() == []


def test_cannot_create_without_a_clear_yes(tools, say, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("hmm maybe")

    assert "not a clear yes" in tools["confirm_and_create_ticket"]()
    assert ta.load_tickets() == []


def test_yes_creates_exactly_one_ticket_and_resets_the_draft(tools, say, draft, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("yes")

    result = tools["confirm_and_create_ticket"]()
    tickets = ta.load_tickets()

    assert len(tickets) == 1
    assert tickets[0]["ticket_id"] in result
    assert (tickets[0]["employee_id"], tickets[0]["category"], tickets[0]["priority"]) == (
        "EMP622", "Hardware", "High"
    )
    assert draft.missing() == list(ca.FIELD_VALIDATORS)  # draft is empty again

    # a second call must not create a duplicate
    assert tools["confirm_and_create_ticket"]().startswith("Cannot create ticket")
    assert len(ta.load_tickets()) == 1


def test_changing_a_field_after_the_summary_requires_a_new_summary(tools, say, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("change the priority to Low")
    tools["save_ticket_field"]("priority", "Low")
    say("yes")

    assert "summary has not been shown" in tools["confirm_and_create_ticket"]()
    assert ta.load_tickets() == []


# ---------- cancellation ----------

def test_cancel_discards_the_draft_and_creates_nothing(tools, say, draft, tickets_file):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("no")

    assert "cancelled" in tools["cancel_ticket_draft"]()
    assert draft.missing() == list(ca.FIELD_VALIDATORS)
    assert ta.load_tickets() == []


# ---------- the employee must always SEE the summary ----------

def test_summary_is_appended_if_the_model_forgot_to_show_it(tools, say):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()

    reply = ca.ensure_summary_shown("Please review the summary above.")

    assert "Employee ID: EMP622" in reply
    assert "Priority: High" in reply


def test_summary_is_not_duplicated_if_the_model_showed_it(tools, say):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    model_reply = "Ticket summary:\n- Employee ID: EMP622 ... yes or no?"

    assert ca.ensure_summary_shown(model_reply) == model_reply


def test_nothing_is_appended_on_later_turns(tools, say):
    fill_draft(tools, say)
    tools["show_ticket_summary"]()
    say("yes")

    assert ca.ensure_summary_shown("Ok") == "Ok"
