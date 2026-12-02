
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent

from src.agents.ticket_agent import get_ticket_status


SIMILARITY_THRESHOLD = 0.35


def create_coordinator_agent(query_engine, llm):

    # Tool 1: Search the IT knowledge base
    def search_knowledge_base(question: str) -> str:
        """Search the IT knowledge base to answer employee IT questions."""

        retrieved_nodes = query_engine.retriever.retrieve(question)

        if not retrieved_nodes:
            return (
                "No relevant information was found in the knowledge base. "
                "Recommend contacting IT support."
            )

        scores = [
            node.score
            for node in retrieved_nodes
            if node.score is not None
        ]

        if not scores or max(scores) < SIMILARITY_THRESHOLD:
            return (
                "No sufficiently relevant information was found. "
                "Recommend contacting IT support."
            )

        response = query_engine.query(question)
        return str(response)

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

    knowledge_tool = FunctionTool.from_defaults(
        fn=search_knowledge_base,
        name="search_knowledge_base",
        description=(
            "Use this tool for employee IT questions, "
            "troubleshooting, and technical guidance."
        )
    )

    ticket_status_tool = FunctionTool.from_defaults(
        fn=check_ticket_status,
        name="check_ticket_status",
        description=(
            "Use this tool when an employee asks about the status "
            "or details of an existing support ticket. "
            "The employee must provide the ticket ID."
        )
    )

    coordinator = FunctionAgent(
        name="CoordinatorAgent",
        description=(
            "Coordinates employee IT support requests "
            "and selects the appropriate support tool."
        ),
        tools=[
            knowledge_tool,
            ticket_status_tool
        ],
        llm=llm,
        system_prompt=(
            "You are the IT Helpdesk Coordinator. "
            "Understand the employee's request and select the appropriate tool. "
            "For IT questions and troubleshooting, use search_knowledge_base. "
            "For existing ticket enquiries, use check_ticket_status. "
            "Never invent ticket details or technical solutions. "
            "If the knowledge tool cannot find relevant information, "
            "explain that IT support is needed. "
            "If an employee wants to create a new ticket, "
            "direct them to select Ticket Agent from the main menu. "
            "Do not claim that a ticket was created unless the tool confirms it."
        )
    )

    return coordinator
