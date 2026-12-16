"""Technician tool: change the status of a support ticket.

Usage (run from the project folder, where data/tickets.json lives):

    python update_ticket.py IT-8F031751 "In Progress"

Allowed changes: Open -> In Progress -> Resolved

Marking a ticket Resolved asks you to record the diagnosis (optional), the
actions you performed and the final resolution first. A technician cannot
close a ticket: the employee reviews the resolution and confirms it (the
ticket becomes Closed) or rejects it (it goes back to In Progress).

Employees see the new status the next time they ask about the ticket.
"""

import sys

from src.agents.ticket_agent import get_ticket_status, update_ticket_status


def ask_for_resolution():
    """Ask the technician to record what was done."""
    print("Record the resolution before marking the ticket Resolved.")
    return {
        "diagnosis": input("Diagnosis / identified cause (optional): "),
        "actions": input("Troubleshooting or repair actions performed: "),
        "resolution": input("Final resolution: "),
    }


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv

    if len(args) != 2:
        print(__doc__.strip())
        return 2

    ticket_id, new_status = args
    before = get_ticket_status(ticket_id.strip())
    resolution = None

    if (
        before
        and before.get("status") == "In Progress"
        and new_status.strip().lower() == "resolved"
    ):
        resolution = ask_for_resolution()

    ticket, error = update_ticket_status(ticket_id, new_status, resolution)

    if error:
        print(f"Error: {error}")
        return 1

    print(f"Ticket {ticket['ticket_id']}: {before['status']} -> {ticket['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
