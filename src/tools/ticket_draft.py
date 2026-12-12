"""The ticket draft: the support ticket being collected from an employee.

TicketDraft holds the four ticket fields, plus the two facts the code uses to
enforce confirmation: which turn the summary was shown on, and what the
employee's latest message was. FIELD_VALIDATORS lists the fields in the order
they are collected and the function that validates each one.

This module only defines the draft. The module-level draft that the default
Coordinator shares, and the turn-tracking helpers that use it, stay in
src/agents/coordinator_agent.py.

It does not import LlamaIndex, so any front end can use it.
"""

from src.agents.ticket_agent import (
    validate_employee_id,
    validate_issue_description,
    validate_category,
    validate_priority,
)

FIELD_VALIDATORS = {
    "employee_id": validate_employee_id,
    "issue_description": validate_issue_description,
    "category": validate_category,
    "priority": validate_priority,
}


class TicketDraft:
    """Holds the ticket being collected, plus two facts the code uses
    to enforce confirmation: which turn the summary was shown on, and
    what the employee's latest message was."""

    def __init__(self):
        self.turn = 0
        self.last_message = ""
        self.reset()

    def reset(self):
        self.fields = {name: None for name in FIELD_VALIDATORS}
        self.summary_turn = None

    def missing(self):
        return [name for name, value in self.fields.items() if value is None]

    def summary_text(self):
        f = self.fields
        return (
            "Ticket summary:\n"
            f"- Employee ID: {f['employee_id']}\n"
            f"- Issue: {f['issue_description']}\n"
            f"- Category: {f['category']}\n"
            f"- Priority: {f['priority']}"
        )
