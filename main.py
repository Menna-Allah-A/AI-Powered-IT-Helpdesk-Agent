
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


STORAGE_DIR = "storage"


def main():
    load_dotenv()

    # Configure models
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Settings.llm = Groq(
        model="openai/gpt-oss-120b",
        temperature=0.3
    )

    # Load existing index or build a new one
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

    # Create RAG query engine
    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    # Ask a question
    question = input("\nEnter your IT question: ")

    response = query_engine.query(question)

    print("\nAnswer:")
    print(response)


if __name__ == "__main__":
    main()
