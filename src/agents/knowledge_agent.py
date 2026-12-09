
from src import config

from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent




def create_knowledge_agent(query_engine, llm):

    def search_knowledge_base(question: str) -> str:
        """Search the IT knowledge base for relevant troubleshooting information."""

        # Retrieve relevant chunks first
        retrieved_nodes = query_engine.retriever.retrieve(question)

        if not retrieved_nodes:
            return (
                "NO_RELEVANT_INFORMATION: The knowledge base does not "
                "contain information relevant to this question. "
                "Tell the employee that the issue needs IT support."
            )

        # Check the highest similarity score
        scores = [
            node.score
            for node in retrieved_nodes
            if node.score is not None
        ]

        if not scores or max(scores) < config.SIMILARITY_THRESHOLD:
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
