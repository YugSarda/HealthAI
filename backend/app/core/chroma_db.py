import chromadb
from typing import List, Dict, Any, Optional

CHROMA_PATH = "chroma_store"

try:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name="medical_documents")
except Exception:
    raise


def store_embeddings(
    texts: List[str],
    metadatas: List[Dict[str, Any]],
    ids: List[str]
) -> bool:
    """
    Store text embeddings in ChromaDB.

    Args:
        texts: List of text strings to embed and store.
        metadatas: List of metadata dicts for each text.
        ids: List of unique IDs for each document.

    Returns:
        True if successful, False otherwise.
    """
    try:
        from app.core.embeddings import embedding_model
        embeddings = embedding_model.encode(texts).tolist()
        collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        return True
    except Exception:
        return False


def delete_by_metadata(metadata_filter: dict) -> bool:
    """
    Delete all embeddings matching a metadata filter.

    Args:
        metadata_filter: Dict of metadata field:value pairs to match.

    Returns:
        True if successful, False otherwise.
    """
    try:
        collection.delete(where=metadata_filter)
        return True
    except Exception:
        return False