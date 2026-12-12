"""The ticket draft: the support ticket being collected from an employee.

TicketDraft holds the four ticket fields, plus the two facts the code uses to
enforce confirmation: which turn the summary was shown on, and what the
employee's latest message was. FIELD_VALIDATORS lists the fields in the order
they are collected and the function that validates each one.

The draft also carries the ticket lifecycle as methods: begin_turn, save_field,
show_summary, confirm_and_create, cancel and ensure_summary_shown. Each one
works on the draft it is called on. The module-level draft that the default
Coordinator shares, and the begin_user_turn / ensure_summary_shown wrappers
that act on it, stay in src/agents/coordinator_agent.py.

It does not import LlamaIndex, so any front end can use it.
"""

import re

from src.agents.ticket_agent import (
    create_ticket,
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

YES_WORDS = {"yes", "y", "yes please", "confirm", "confirmed", "ok", "okay", "sure", "create it", "yes create it"}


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

    def begin_turn(self, message):
        """Call once per employee message, before the agent runs."""
        self.turn += 1
        self.last_message = message

    def ensure_summary_shown(self, reply):
        """If the summary was created this turn but the model's reply does not
        contain it, append it. The employee must always SEE what they confirm."""

        if (
            self.summary_turn == self.turn
            and str(self.fields["employee_id"]) not in reply
        ):
            return reply.rstrip() + "\n\n" + self.summary_text()

        return reply

    def save_field(self, field_name, value):
        """Validate one value and save it, but only if the employee actually
        said it in their latest message."""

        validator = FIELD_VALIDATORS.get(field_name)

        if validator is None:
            return f"Unknown field '{field_name}'. Valid fields: {', '.join(FIELD_VALIDATORS)}."

        clean_value, error = validator(value)

        if error:
            return f"NOT SAVED. {error} Ask the employee again."

        # The employee must have actually said it in their latest message.
        if field_name == "issue_description":
            said_it = clean_value.lower() in self.last_message.lower()
        else:
            said_it = bool(
                re.search(
                    r"\b" + re.escape(clean_value) + r"\b",
                    self.last_message,
                    re.IGNORECASE,
                )
            )

        if not said_it:
            return (
                f"NOT SAVED. The employee did not provide the {field_name} "
                "in their latest message. Never guess it. Ask them for it."
            )

        self.fields[field_name] = clean_value
        self.summary_turn = None  # any change needs a fresh summary

        missing = self.missing()

        if missing:
            return f"Saved {field_name}. Still missing: {', '.join(missing)}. Ask for the next one."

        return "Saved. All fields collected. Call show_ticket_summary next."

    def show_summary(self):
        """Mark the summary as shown on this turn and return the text the
        employee must see."""

        missing = self.missing()

        if missing:
            return f"Cannot show summary yet. Missing: {', '.join(missing)}."

        self.summary_turn = self.turn

        return (
            "Show this summary to the employee exactly, then ask them to "
            "reply yes to create the ticket or no to cancel. Do NOT create "
            "the ticket in this turn.\n\n"
            + self.summary_text()
        )

    def confirm_and_create(self):
        """Create the ticket, but only after every confirmation rule holds:
        all fields saved, summary shown, a later turn, and an explicit yes."""

        if self.missing():
            return "Cannot create ticket: some fields are still missing."

        if self.summary_turn is None:
            return "Cannot create ticket: the summary has not been shown yet."

        if self.turn <= self.summary_turn:
            return "Cannot create ticket: wait for the employee's reply to the summary."

        reply = self.last_message.strip().lower().rstrip(".!")

        if reply not in YES_WORDS:
            return (
                "Cannot create ticket: the employee's latest message is not a "
                "clear yes. Ask them to reply 'yes' to create or 'no' to cancel."
            )

        f = self.fields

        ticket = create_ticket(
            employee_id=f["employee_id"],
            issue_description=f["issue_description"],
            category=f["category"],
            priority=f["priority"],
        )

        self.reset()

        return (
            "Ticket created successfully.\n"
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Status: {ticket['status']}"
        )

    def cancel(self):
        """Discard the ticket being collected."""

        self.reset()
        return "Ticket draft cancelled. Nothing was created."
