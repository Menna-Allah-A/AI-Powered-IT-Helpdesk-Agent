
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent

from src.tools.knowledge import find_relevant_nodes




def create_knowledge_agent(query_engine, llm):

    def search_knowledge_base(question: str) -> str:
        """Search the IT knowledge base for relevant troubleshooting information."""

        # Retrieve relevant chunks first
        retrieved_nodes, relevant_nodes = find_relevant_nodes(query_engine, question)

        if not retrieved_nodes:
            return (
                "NO_RELEVANT_INFORMATION: The knowledge base does not "
                "contain information relevant to this question. "
                "Tell the employee that the issue needs IT support."
            )

        # Require at least one chunk that passes the similarity threshold
        if not relevant_nodes:
            return (
                "NO_RELEVANT_INFORMATION: The retrieved documents are "
                "not sufficiently relevant to this question. "
                "Tell the employee that the issue needs IT support."
            )

        # Generate an answer only when relevant information is found
        response = query_engine.query(question)

        return str(response)

    knowledge_tool = FunctionTool.from_defaults(
        fn=search_knowledge_base,
        name="search_knowledge_base",
        description=(
            "Search the IT knowledge base for troubleshooting information. "
            "Use this tool to answer employee IT questions."
        )
    )

    agent = FunctionAgent(
        name="KnowledgeAgent",
        description="An IT support specialist that answers questions using the knowledge base.",
        tools=[knowledge_tool],
        llm=llm,
        system_prompt=(
            "You are an IT Knowledge Agent. "
            "Always use the search_knowledge_base tool for IT questions. "
            "Base answers on the retrieved information. "
            "If the tool returns NO_RELEVANT_INFORMATION, "
            "do not invent a solution. Explain that the knowledge base "
            "does not cover the issue and recommend contacting IT support. "
            "Never present unsupported information as verified guidance."
        )
    )

    return agent
