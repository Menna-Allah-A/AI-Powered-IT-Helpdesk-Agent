
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from llama_index.core import (
    Settings,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

from src.ingestion.loader import load_documents, split_documents
from src.agents.knowledge_agent import create_knowledge_agent
from src.agents.ticket_agent import ticket_chat
from src.agents.coordinator_agent import create_coordinator_agent


STORAGE_DIR = "storage"


def main():
    # 1. Load environment variables
    load_dotenv()

    # 2. Configure embedding model
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 3. Configure LLM
    Settings.llm = Groq(
        model="openai/gpt-oss-120b",
        temperature=0.3
    )

    # 4. Load or build vector index
    if Path(STORAGE_DIR).exists():
        print("Loading saved vector index...")

        storage_context = StorageContext.from_defaults(
            persist_dir=STORAGE_DIR
        )

        index = load_index_from_storage(storage_context)

    else:
        print("Building vector index...")

        documents = load_documents()
        nodes = split_documents(documents)

        print(f"Documents loaded: {len(documents)}")
        print(f"Chunks generated: {len(nodes)}")

        index = VectorStoreIndex(nodes)

        index.storage_context.persist(
            persist_dir=STORAGE_DIR
        )

        print("Vector index saved successfully!")

    # 5. Create query engine
    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    # 6. Create Knowledge Agent
    knowledge_agent = create_knowledge_agent(
        query_engine=query_engine,
        llm=Settings.llm
    )

    # 7. Create Coordinator Agent
    coordinator_agent = create_coordinator_agent(
        query_engine=query_engine,
        llm=Settings.llm
    )

    print("\nIT Helpdesk System is ready!")

    # 8. Interactive application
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
                    "Type 'back' to return to the main menu."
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
                    "Type 'back' to return to the main menu."
                )

                while True:
                    message = input("\nYou: ").strip()

                    if message.lower() in ["back", "exit", "quit"]:
                        break

                    if not message:
                        continue

                    try:
                        response = await coordinator_agent.run(
                            user_msg=message
                        )

                        print(f"\nCoordinator:\n{response}")

                    except Exception as error:
                        print(f"\nError: {error}")

            # EXIT
            elif choice == "4":
                print("\nGoodbye!")
                break

            else:
                print("\nInvalid choice. Please choose 1, 2, 3, or 4.")

    # 9. Run application
    asyncio.run(chat())


if __name__ == "__main__":
    main()
