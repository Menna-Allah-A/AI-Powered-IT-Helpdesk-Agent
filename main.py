
import asyncio

from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.memory import Memory

from src.ingestion.loader import load_documents, split_documents
from src.ingestion.vector_store import (
    build_vector_index,
    load_vector_index,
    get_collection_count,
)

from src.agents.knowledge_agent import create_knowledge_agent
from src.agents.ticket_agent import ticket_chat
from src.agents.coordinator_agent import create_coordinator_agent, begin_user_turn, ensure_summary_shown
from src.observability import setup_logging, run_agent_logged


def main():
    # 1. Load environment variables
    load_dotenv()

    # Write one JSON line per Coordinator run to logs/events.jsonl
    setup_logging()

    # 2. Configure embedding model
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 3. Configure LLM
    Settings.llm = Groq(
        model="openai/gpt-oss-120b",
        temperature=1.0
    )

    # 4. Check ChromaDB
    vector_count = get_collection_count()

    # 5. Load or build vector index
    if vector_count > 0:
        print("Loading existing ChromaDB index...")

        index = load_vector_index()

    else:
        print("Building ChromaDB index...")

        documents = load_documents()
        nodes = split_documents(documents)

        print(f"Documents loaded: {len(documents)}")
        print(f"Chunks generated: {len(nodes)}")

        index = build_vector_index(nodes)

        print("ChromaDB index created successfully!")

    print(f"Vectors stored in ChromaDB: {get_collection_count()}")

    # 6. Create query engine
    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    # 7. Create Knowledge Agent
    knowledge_agent = create_knowledge_agent(
        query_engine=query_engine,
        llm=Settings.llm
    )

    # 8. Create Coordinator Agent
    coordinator_agent = create_coordinator_agent(
        query_engine=query_engine,
        llm=Settings.llm
    )
    coordinator_memory = Memory.from_defaults(
    session_id="coordinator_session",
    token_limit=8000
    )

    print("\nIT Helpdesk System is ready!")

    # 9. Interactive application
    async def chat():

        while True:
            print("\n========== IT HELPDESK ==========")
            print("1. Knowledge Agent")
            print("2. Ticket Agent")
            print("3. Coordinator Agent")
            print("4. Exit")

            choice = input("\nChoose an option: ").strip()

            # KNOWLEDGE AGENT
            if choice == "1":

                print(
                    "\nKnowledge Agent selected. "
                    "Type 'back' to return to the menu."
                )

                while True:
                    message = input("\nYou: ").strip()

                    if message.lower() in ["back", "exit", "quit"]:
                        break

                    if not message:
                        continue

                    try:
                        response = await knowledge_agent.run(
                            user_msg=message
                        )

                        print(f"\nKnowledge Agent:\n{response}")

                    except Exception as error:
                        print(f"\nError: {error}")

            # TICKET AGENT
            elif choice == "2":
                await ticket_chat()

            # COORDINATOR AGENT
            elif choice == "3":

                print(
                    "\nCoordinator Agent selected. "
                    "Type 'back' to return to the menu."
                )

                while True:
                    message = input("\nYou: ").strip()

                    if message.lower() in ["back", "exit", "quit"]:
                        break

                    if not message:
                        continue

                    begin_user_turn(message)

                    try:
                        response = await run_agent_logged(
                            coordinator_agent,
                            message,
                            label="coordinator",
                            memory=coordinator_memory,
                        )

                        reply = ensure_summary_shown(str(response))
                        print(f"\nCoordinator:\n{reply}")

                    except Exception as error:
                        print(f"\nError: {error}")

            # EXIT
            elif choice == "4":
                print("\nGoodbye!")
                break

            else:
                print("\nInvalid choice. Please choose 1, 2, 3, or 4.")

    # 10. Run application
    asyncio.run(chat())


if __name__ == "__main__":
    main()
