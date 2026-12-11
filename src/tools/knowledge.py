"""Shared knowledge-base search logic.

Both agents search the same ChromaDB index and apply the same relevance rule:
a retrieved chunk counts as relevant only if it has a score and that score is
at least config.SIMILARITY_THRESHOLD. The agents differ in what they do next
(the Coordinator hands the relevant text to the model, the Knowledge Agent
asks the query engine to generate an answer), so only the shared part lives
here.

This module does not import LlamaIndex, so any front end (an agent, a test,
later an MCP server) can use it.
"""

from src import config  # read config.SIMILARITY_THRESHOLD at call time, never copy it

NO_RELEVANT_DOCUMENTATION = (
    "NO_RELEVANT_INFORMATION: "
    "No sufficiently relevant documentation was found."
)


def find_relevant_nodes(query_engine, question):
    """Retrieve chunks for the question and pick the relevant ones.

    Returns (retrieved_nodes, relevant_nodes): everything the retriever
    returned, and the subset that passes the threshold, in retrieval order.
    """
    retrieved_nodes = query_engine.retriever.retrieve(question)

    relevant_nodes = [
        node for node in retrieved_nodes
        if node.score is not None
        and node.score >= config.SIMILARITY_THRESHOLD
    ]

    return retrieved_nodes, relevant_nodes


def format_documents(nodes):
    """Number the chunks and join them: 'Document 1:\\n<text>\\n\\nDocument 2:...'"""
    return "\n\n".join(
        f"Document {i}:\n{node.get_content()}"
        for i, node in enumerate(nodes, start=1)
    )


def search_knowledge_documents(query_engine, question):
    """Return the relevant documentation text, or the NO_RELEVANT_INFORMATION marker."""
    _, relevant_nodes = find_relevant_nodes(query_engine, question)

    if not relevant_nodes:
        return NO_RELEVANT_DOCUMENTATION

    return format_documents(relevant_nodes)
