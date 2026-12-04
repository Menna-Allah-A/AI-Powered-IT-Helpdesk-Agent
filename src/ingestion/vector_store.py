
import chromadb

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore


CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "it_knowledge_base"


def get_chroma_collection():
    """Connect to the persistent ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    return collection


def create_vector_store():
    """Create a LlamaIndex vector store connected to ChromaDB."""

    collection = get_chroma_collection()

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    return vector_store


def get_collection_count():
    """Return the number of stored records."""

    collection = get_chroma_collection()

    return collection.count()


def build_vector_index(nodes):
    """Generate embeddings and store nodes in ChromaDB."""

    vector_store = create_vector_store()

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True
    )

    return index


def load_vector_index():
    """Load an existing index from ChromaDB."""

    vector_store = create_vector_store()

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store
    )

    return index
