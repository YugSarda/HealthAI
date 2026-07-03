from typing import List, Dict, Any, Optional

from app.core.chroma_db import collection
from app.core.embeddings import embedding_model


def search_vector(
    query: str,
    n_results: int = 5,
    metadata_filter: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """
    Search the vector store with optional metadata filtering.

    Args:
        query: The search query string.
        n_results: Number of results to return (default 5).
        metadata_filter: Optional dict of metadata field:value pairs to filter on.

    Returns:
        Dict containing documents, distances, and metadata from ChromaDB.
    """
    if not query or not query.strip():
        return {"documents": [[]], "distances": [[]], "metadatas": [[]]}

    try:
        embedding = embedding_model.encode(query).tolist()

        where_filter = None
        if metadata_filter and len(metadata_filter) > 0:
            where_filter = {k: v for k, v in metadata_filter.items() if v}

        results = collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            where=where_filter
        )

        return results

    except Exception:
        return {"documents": [[]], "distances": [[]], "metadatas": [[]]}