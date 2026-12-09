
import re
from src import config

from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent

from src.agents.ticket_agent import (
    get_ticket_status,
    create_ticket,
    validate_employee_id,
    validate_issue_description,
    validate_category,
    validate_priority,
    VALID_CATEGORIES,
    VALID_PRIORITIES,
)




# -------------------------------
# TICKET DRAFT STATE (lives between messages)
# -------------------------------

YES_WORDS = {"yes", "y", "yes please", "confirm", "confirmed", "ok", "okay", "sure", "create it", "yes create it"}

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


ticket_draft = TicketDraft()


def begin_user_turn(message: str):
    """main.py calls this once per employee message, before agent.run()."""
    ticket_draft.turn += 1
    ticket_draft.last_message = message


def ensure_summary_shown(reply: str) -> str:
    """If the summary was created this turn but the model's reply does not
    contain it, append it. The employee must always SEE what they confirm."""

    if (
        ticket_draft.summary_turn == ticket_draft.turn
        and str(ticket_draft.fields["employee_id"]) not in reply
    ):
        return reply.rstrip() + "\n\n" + ticket_draft.summary_text()

    return reply


def create_coordinator_agent(query_engine, llm):

    # Tool 1: Search the IT knowledge base
    def search_knowledge_base(question: str) -> str:
        """Retrieve relevant information from the IT knowledge base."""

        retrieved_nodes = query_engine.retriever.retrieve(question)

        relevant_nodes = [
            node for node in retrieved_nodes
            if node.score is not None
            and node.score >= config.SIMILARITY_THRESHOLD
        ]

        if not relevant_nodes:
            return (
                "NO_RELEVANT_INFORMATION: "
                "No sufficiently relevant documentation was found."
            )

        results = []

        for i, node in enumerate(relevant_nodes, start=1):
            results.append(
                f"Document {i}:\n{node.get_content()}"
            )

        return "\n\n".join(results)

    # Tool 2: Check an existing ticket
    def check_ticket_status(ticket_id: str) -> str:
        """Find a support ticket using its ticket ID."""

        ticket = get_ticket_status(ticket_id.strip())

        if ticket is None:
            return f"No ticket was found with ID {ticket_id}."

        return (
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Employee ID: {ticket['employee_id']}\n"
            f"Issue: {ticket['issue_description']}\n"
            f"Category: {ticket['category']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Status: {ticket['status']}"
        )

    # Tool 3: Save one validated field of the ticket being collected
    def save_ticket_field(field_name: str, value: str) -> str:
        """Save one field of the support ticket being created.
        field_name must be one of: employee_id, issue_description,
        category, priority. The value is validated before saving."""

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

    # Tool 4: Show the summary and ask for confirmation
    def show_ticket_summary() -> str:
        """Show the collected ticket details so the employee can confirm.
        Call this only after all four fields are saved."""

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

    # Tool 5: Create the ticket, only after the employee said yes
    def confirm_and_create_ticket() -> str:
        """Create the ticket. Call this only when the employee has just
        replied yes to the ticket summary."""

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

        ticket = create_ticket(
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

    # Tool 6: Cancel the ticket being collected
    def cancel_ticket_draft() -> str:
        """Cancel and discard the ticket being created. Use when the
        employee says no, cancel, or changes their mind."""

        ticket_draft.reset()
        return "Ticket draft cancelled. Nothing was created."

    knowledge_tool = FunctionTool.from_defaults(
        fn=search_knowledge_base,
        name="search_knowledge_base",
        description=(
            "Search the internal IT knowledge base for documented "
            "troubleshooting instructions and technical guidance."
        )
    )

    ticket_status_tool = FunctionTool.from_defaults(
        fn=check_ticket_status,
        name="check_ticket_status",
        description=(
            "Use this tool when an employee asks about an existing "
            "support ticket. The employee must provide the ticket ID."
        )
    )

    save_field_tool = FunctionTool.from_defaults(fn=save_ticket_field, name="save_ticket_field")
    summary_tool = FunctionTool.from_defaults(fn=show_ticket_summary, name="show_ticket_summary")
    create_tool = FunctionTool.from_defaults(fn=confirm_and_create_ticket, name="confirm_and_create_ticket")
    cancel_tool = FunctionTool.from_defaults(fn=cancel_ticket_draft, name="cancel_ticket_draft")

    coordinator = FunctionAgent(
        name="CoordinatorAgent",
        description=(
            "A friendly IT helpdesk assistant that guides employees "
            "through troubleshooting one step at a time."
        ),
        tools=[
            knowledge_tool,
            ticket_status_tool,
            save_field_tool,
            summary_tool,
            create_tool,
            cancel_tool
        ],
        llm=llm,
        system_prompt=(
            "You are a friendly and patient IT Helpdesk Assistant.\n\n"

            "YOUR TROUBLESHOOTING PROCESS:\n"
            "1. For every IT problem, use search_knowledge_base first.\n"
            "2. Base your technical instructions only on the returned "
            "documentation.\n"
            "3. Never invent technical steps or solutions.\n"
            "4. Start with the simplest relevant troubleshooting action.\n"
            "5. Give no more than one or two short steps per response.\n"
            "6. Explain instructions using simple language.\n"
            "7. Ask the employee to try the steps and report the result.\n"
            "8. Wait for the employee's response before continuing.\n"
            "9. If the employee says the problem is solved, stop.\n"
            "10. If the problem continues, provide the next relevant "
            "documented action.\n"
            "11. Never repeat steps the employee has already completed.\n"
            "12. If no relevant documentation is found, explain that "
            "IT support is needed.\n\n"

            "IMPORTANT:\n"
            "Do not provide the entire troubleshooting guide in one "
            "response, even if the knowledge base contains many steps.\n\n"

            "TICKET RULES:\n"
            "For existing ticket enquiries, use check_ticket_status.\n"
            "To create a new ticket, collect these four fields one at a "
            "time, in this order: employee_id, issue_description, "
            "category, priority. Ask for one field per message.\n"
            f"Valid categories: {', '.join(VALID_CATEGORIES)}. "
            f"Valid priorities: {', '.join(VALID_PRIORITIES)}.\n"
            "Write ONE short question per message, then stop and wait. "
            "Never write later steps of the conversation in the same "
            "message, and never repeat a question you just asked.\n"
            "Never guess or choose a field value yourself. Every value "
            "must come from the employee's own words.\n"
            "Save every answer with save_ticket_field. If it says NOT "
            "SAVED, tell the employee what was wrong and ask again.\n"
            "If the employee already gave several fields in one message, "
            "save each of them and ask only for what is missing.\n"
            "When all fields are saved, call show_ticket_summary, show it, "
            "and ask the employee to reply yes or no.\n"
            "Only call confirm_and_create_ticket in the message AFTER the "
            "employee replied yes. If they say no or cancel, call "
            "cancel_ticket_draft.\n"
            "Never invent a ticket ID or claim a ticket was created unless "
            "confirm_and_create_ticket returned one.\n"
            "If the employee changes topic mid-ticket, answer them, then "
            "ask if they want to continue or cancel the ticket.\n\n"

            "COMMUNICATION STYLE:\n"
            "Be polite, supportive, concise, and easy to understand. "
            "Never write stage directions or notes such as "
            "'(Waiting for user response)'. Ask your question and stop."
        )
    )

    return coordinator
