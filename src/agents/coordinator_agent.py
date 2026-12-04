
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent

from src.agents.ticket_agent import get_ticket_status


SIMILARITY_THRESHOLD = 0.35


def create_coordinator_agent(query_engine, llm):

    # Tool 1: Search the IT knowledge base
    def search_knowledge_base(question: str) -> str:
        """Retrieve relevant information from the IT knowledge base."""

        retrieved_nodes = query_engine.retriever.retrieve(question)

        relevant_nodes = [
            node for node in retrieved_nodes
            if node.score is not None
            and node.score >= SIMILARITY_THRESHOLD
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

    coordinator = FunctionAgent(
        name="CoordinatorAgent",
        description=(
            "A friendly IT helpdesk assistant that guides employees "
            "through troubleshooting one step at a time."
        ),
        tools=[
            knowledge_tool,
            ticket_status_tool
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
            "For new ticket requests, direct the employee to select "
            "Ticket Agent from the main menu.\n"
            "Never invent ticket details or claim a ticket was created "
            "without confirmation.\n\n"

            "COMMUNICATION STYLE:\n"
            "Be polite, supportive, concise, and easy to understand."
        )
    )

    return coordinator
