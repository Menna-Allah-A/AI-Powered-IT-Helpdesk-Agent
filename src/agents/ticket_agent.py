
import json
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone


TICKETS_FILE = Path("data/tickets.json")

VALID_CATEGORIES = [
    "Hardware",
    "Software",
    "Network",
    "Access",
    "Other"
]

VALID_PRIORITIES = [
    "Low",
    "Medium",
    "High",
    "Critical"
]

VALID_STATUSES = [
    "Open",
    "In Progress",
    "Resolved",
    "Closed"
]

# The status a technician may move a ticket to next. Only the employee can
# leave Resolved (confirm -> Closed, reject -> In Progress), and a closed
# ticket stays closed.
STATUS_TRANSITIONS = {
    "Open": ["In Progress"],
    "In Progress": ["Resolved"],
    "Resolved": [],
    "Closed": [],
}


# -------------------------------
# DATABASE FUNCTIONS
# -------------------------------

def load_tickets():
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not TICKETS_FILE.exists():
        return []

    with open(TICKETS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_tickets(tickets):
    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(TICKETS_FILE, "w", encoding="utf-8") as file:
        json.dump(tickets, file, indent=4, ensure_ascii=False)


def create_ticket(employee_id, issue_description, category, priority):
    tickets = load_tickets()

    ticket = {
        "ticket_id": f"IT-{uuid.uuid4().hex[:8].upper()}",
        "employee_id": employee_id,
        "issue_description": issue_description,
        "category": category,
        "priority": priority,
        "status": "Open",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    tickets.append(ticket)
    save_tickets(tickets)

    return ticket


def get_ticket_status(ticket_id):
    tickets = load_tickets()

    for ticket in tickets:
        if ticket["ticket_id"].lower() == ticket_id.lower():
            return ticket

    return None


def clean_resolution(resolution):
    """Return (details, None) or (None, error_message).

    A technician must record what was done before a ticket can be Resolved.
    The diagnosis is optional; the actions taken and the final resolution are
    required.
    """
    if not isinstance(resolution, dict):
        resolution = {}

    details = {
        key: str(resolution.get(key) or "").strip()
        for key in ("diagnosis", "actions", "resolution")
    }

    if not details["actions"] or not details["resolution"]:
        return None, (
            "Record the resolution details before marking a ticket Resolved: "
            "the actions taken and the final resolution are required."
        )

    return details, None


def update_ticket_status(ticket_id, new_status, resolution=None):
    """Move a ticket to a new status (a technician action).

    Moving to Resolved needs resolution details (see clean_resolution). The
    technician cannot close a ticket or reopen a Resolved one: only the
    employee can, with confirm_resolution or reject_resolution.

    Return (ticket, None) on success, or (None, error_message) when nothing
    was changed. The status and the ticket ID are matched case-insensitively.
    """
    clean_status = next(
        (status for status in VALID_STATUSES
         if (new_status or "").strip().lower() == status.lower()),
        None
    )

    if clean_status is None:
        return None, f"Invalid status. Choose one of: {', '.join(VALID_STATUSES)}."

    ticket_id = (ticket_id or "").strip()
    tickets = load_tickets()

    ticket = next(
        (t for t in tickets if t["ticket_id"].lower() == ticket_id.lower()),
        None
    )

    if ticket is None:
        return None, f"No ticket was found with ID {ticket_id}."

    current_status = ticket.get("status")

    if current_status not in STATUS_TRANSITIONS:
        return None, (
            f"Ticket {ticket['ticket_id']} has an unrecognised status "
            f"'{current_status}', so it cannot be changed here."
        )

    if clean_status == current_status:
        return None, f"Ticket {ticket['ticket_id']} is already {current_status}."

    allowed = STATUS_TRANSITIONS[current_status]

    if clean_status not in allowed:
        if allowed:
            hint = f"Allowed next status: {', '.join(allowed)}."
        elif current_status == "Resolved":
            hint = (
                "Only the employee can close or reopen a resolved ticket, "
                "by reviewing the resolution."
            )
        else:
            hint = "A closed ticket cannot be changed."

        return None, (
            f"Cannot change ticket {ticket['ticket_id']} from "
            f"{current_status} to {clean_status}. {hint}"
        )

    now = datetime.now(timezone.utc).isoformat()

    if clean_status == "Resolved":
        details, error = clean_resolution(resolution)

        if error:
            return None, error

        details["resolved_at"] = now
        ticket["resolution"] = details

    ticket["status"] = clean_status
    ticket["updated_at"] = now
    save_tickets(tickets)

    return ticket, None


def _review_resolution(ticket_id, employee_id, new_status):
    """An employee action on a Resolved ticket: Closed (confirm) or In Progress (reject).

    A basic MVP check: the employee ID must match the ticket's employee ID.
    Return (ticket, None) on success, or (None, error_message) when nothing
    was changed.
    """
    ticket_id = (ticket_id or "").strip()
    tickets = load_tickets()

    ticket = next(
        (t for t in tickets if t["ticket_id"].lower() == ticket_id.lower()),
        None
    )

    if ticket is None:
        return None, f"No ticket was found with ID {ticket_id}."

    if ticket.get("status") != "Resolved":
        return None, (
            f"Ticket {ticket['ticket_id']} is not waiting for your review "
            f"(its status is {ticket.get('status')})."
        )

    clean_id, error = validate_employee_id(employee_id or "")

    if error or clean_id != ticket.get("employee_id"):
        return None, "That employee ID does not match this ticket."

    now = datetime.now(timezone.utc).isoformat()
    ticket["status"] = new_status
    ticket["updated_at"] = now

    if new_status == "Closed":
        ticket["closed_at"] = now
    elif "resolution" in ticket:
        # keep the rejected resolution; the technician must record a new one
        ticket.setdefault("previous_resolutions", []).append(ticket.pop("resolution"))

    save_tickets(tickets)

    return ticket, None


def confirm_resolution(ticket_id, employee_id):
    """The employee confirms the issue is fixed: Resolved -> Closed."""
    return _review_resolution(ticket_id, employee_id, "Closed")


def reject_resolution(ticket_id, employee_id):
    """The employee says the issue is still there: Resolved -> In Progress."""
    return _review_resolution(ticket_id, employee_id, "In Progress")


# -------------------------------
# PURE VALIDATORS (no input/print, reusable by any agent)
# -------------------------------

def validate_employee_id(value):
    """Return (clean_value, None) if valid, else (None, error_message)."""
    value = value.strip().upper()
    if re.fullmatch(r"EMP\d{3,6}", value):
        return value, None
    return None, "Invalid employee ID. It must be EMP followed by 3 to 6 digits, for example EMP001."


def validate_issue_description(value):
    value = value.strip()
    if 10 <= len(value) <= 500:
        return value, None
    return None, "The description must contain 10 to 500 characters."


def validate_category(value):
    for category in VALID_CATEGORIES:
        if value.strip().lower() == category.lower():
            return category, None
    return None, f"Invalid category. Choose one of: {', '.join(VALID_CATEGORIES)}."


def validate_priority(value):
    for priority in VALID_PRIORITIES:
        if value.strip().lower() == priority.lower():
            return priority, None
    return None, f"Invalid priority. Choose one of: {', '.join(VALID_PRIORITIES)}."


# -------------------------------
# INPUT AND VALIDATION FUNCTIONS
# -------------------------------

def get_input(prompt):
    """
    Read input.
    Return None if the user types 'back'.
    """

    value = input(prompt).strip()

    if value.lower() == "back":
        return None

    return value


def get_employee_id():
    """EMP followed by 3 to 6 digits."""

    while True:
        value = get_input("Employee ID: ")

        if value is None:
            return None

        value = value.upper()

        if re.fullmatch(r"EMP\d{3,6}", value):
            return value

        print("Invalid ID. Example: EMP001")


def get_issue_description():
    """Require an issue description between 10 and 500 characters."""

    while True:
        value = get_input("Describe the issue: ")

        if value is None:
            return None

        if not 10 <= len(value) <= 500:
            print("Description must contain 10–500 characters.")
            continue

        return value


def get_category():
    """Accept only predefined categories."""

    while True:
        print("\nCategories:", ", ".join(VALID_CATEGORIES))

        value = get_input("Category: ")

        if value is None:
            return None

        for category in VALID_CATEGORIES:
            if value.lower() == category.lower():
                return category

        print("Invalid category. Please choose from the listed options.")


def get_priority():
    """Accept only predefined priorities."""

    while True:
        print("\nPriorities:", ", ".join(VALID_PRIORITIES))

        value = get_input("Priority: ")

        if value is None:
            return None

        for priority in VALID_PRIORITIES:
            if value.lower() == priority.lower():
                return priority

        print("Invalid priority. Please choose Low, Medium, High, or Critical.")


def get_confirmation():
    """Accept only yes or no."""

    while True:
        value = get_input("\nCreate this ticket? (yes/no): ")

        if value is None:
            return None

        if value.lower() in ["yes", "y"]:
            return True

        if value.lower() in ["no", "n"]:
            return False

        print("Invalid response. Please enter yes or no.")


# -------------------------------
# TICKET CREATION
# -------------------------------

def handle_ticket_creation():

    print("\n========== CREATE TICKET ==========")
    print("Type 'back' at any prompt to return to the menu.")

    employee_id = get_employee_id()

    if employee_id is None:
        return

    issue_description = get_issue_description()

    if issue_description is None:
        return

    category = get_category()

    if category is None:
        return

    priority = get_priority()

    if priority is None:
        return

    # Display ticket summary
    print("\n========== TICKET SUMMARY ==========")
    print(f"Employee ID: {employee_id}")
    print(f"Issue: {issue_description}")
    print(f"Category: {category}")
    print(f"Priority: {priority}")

    confirmation = get_confirmation()

    if confirmation is None:
        print("\nReturning to menu. Ticket was not created.")
        return

    if not confirmation:
        print("\nTicket creation cancelled.")
        return

    ticket = create_ticket(
        employee_id=employee_id,
        issue_description=issue_description,
        category=category,
        priority=priority
    )

    print("\nTicket created successfully!")
    print(f"Ticket ID: {ticket['ticket_id']}")
    print(f"Status: {ticket['status']}")


# -------------------------------
# TICKET STATUS
# -------------------------------

def review_resolution(ticket):
    """Show the technician's resolution and let the employee confirm or reject it."""

    print("\nThis ticket has been marked Resolved by IT.")

    details = ticket.get("resolution")

    if details:
        print("\nResolution recorded by IT:")
        if details.get("diagnosis"):
            print(f"  Diagnosis:     {details['diagnosis']}")
        print(f"  Actions taken: {details.get('actions', '')}")
        print(f"  Resolution:    {details.get('resolution', '')}")
    else:
        print("\nNo resolution details were recorded for this ticket.")

    while True:
        answer = get_input(
            "\nIs your issue fixed? "
            "yes = close the ticket, no = send it back to IT, back = decide later: "
        )

        if answer is None:
            return

        answer = answer.lower()

        if answer in ("yes", "no"):
            break

        print("Please type yes or no.")

    employee_id = get_employee_id()

    if employee_id is None:
        return

    review = confirm_resolution if answer == "yes" else reject_resolution
    updated, error = review(ticket["ticket_id"], employee_id)

    if error:
        print(f"\n{error}")
    elif answer == "yes":
        print(f"\nThank you. Ticket {updated['ticket_id']} is now Closed.")
    else:
        print(f"\nTicket {updated['ticket_id']} is back In Progress. IT will look at it again.")


def handle_ticket_status():

    print("\n========== CHECK TICKET ==========")
    print("Type 'back' to return to the menu.")

    ticket_id = get_input("Enter ticket ID: ")

    if ticket_id is None:
        return

    if not re.fullmatch(r"IT-[A-Fa-f0-9]{8}", ticket_id):
        print("Invalid ticket ID format. Example: IT-9FA047E1")
        return

    ticket = get_ticket_status(ticket_id)

    if ticket:
        print("\nTicket details:")
        print(json.dumps(ticket, indent=4))

        if ticket.get("status") == "Resolved":
            review_resolution(ticket)
    else:
        print("\nNo ticket found with that ID.")


# -------------------------------
# TICKET AGENT MENU
# -------------------------------

async def ticket_chat():

    print("\n========== TICKET AGENT ==========")

    while True:
        print("\n1. Create a support ticket")
        print("2. Check ticket status")
        print("3. Return to main menu")

        choice = input("\nChoose an option: ").strip()

        if choice == "1":
            handle_ticket_creation()

        elif choice == "2":
            handle_ticket_status()

        elif choice == "3" or choice.lower() == "back":
            print("\nReturning to main menu...")
            break

        else:
            print("Invalid choice. Please choose 1, 2, or 3.")
