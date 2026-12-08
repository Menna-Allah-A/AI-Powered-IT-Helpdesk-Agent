from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.ingestion.vector_store import load_vector_index, get_collection_count

load_dotenv()

Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Vectors in ChromaDB:", get_collection_count())

retriever = load_vector_index().as_retriever(similarity_top_k=5)

queries = [
    "my computer is slow",
    "my laptop is slow and lagging",
    "computer running slowly troubleshooting",
]

for query in queries:
    print("\nQUERY:", query)
    for node in retriever.retrieve(query):
        print(f"  {node.score:.3f}  {node.metadata.get('file_name')}")