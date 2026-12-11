"""Shared ticket-status lookup.

Turns a ticket ID into the text the Coordinator shows the model. Reading the
tickets file stays in src/agents/ticket_agent.py; this module only adds the
lookup-and-format step on top of it.
"""

from src.agents.ticket_agent import get_ticket_status


def format_ticket_status(ticket):
    """Format a stored ticket (a dict) as the six status lines."""
    return (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Employee ID: {ticket['employee_id']}\n"
        f"Issue: {ticket['issue_description']}\n"
        f"Category: {ticket['category']}\n"
        f"Priority: {ticket['priority']}\n"
        f"Status: {ticket['status']}"
    )


def get_ticket_status_text(ticket_id):
    """Look up a ticket and return its status text, or a not-found message.

    Surrounding spaces are ignored for the lookup, but the not-found message
    repeats the ID exactly as it was given.
    """
    ticket = get_ticket_status(ticket_id.strip())

    if ticket is None:
        return f"No ticket was found with ID {ticket_id}."

    return format_ticket_status(ticket)
