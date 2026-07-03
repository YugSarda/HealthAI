"""
Cross-encoder Reranker for Hybrid RAG.
"""

from typing import List, Dict, Any, Optional

_reranker_model = None


def _get_reranker():
    global _reranker_model
    if _reranker_model is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        except Exception:
            _reranker_model = None
    return _reranker_model


def rerank_documents(
    query: str,
    documents: List[str],
    metadata: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Rerank documents by relevance to the query using cross-encoder.

    Args:
        query: The search query.
        documents: List of document texts.
        metadata: Optional list of metadata dicts corresponding to documents.
        top_k: Number of top results to return.

    Returns:
        List of dicts with 'document', 'score', and 'metadata' keys, sorted by score descending.
    """
    if not documents:
        return []

    if metadata is None:
        metadata = [{} for _ in documents]

    model = _get_reranker()
    if model is None:
        return [
            {"document": doc, "score": 1.0 / (i + 1), "metadata": meta or {}}
            for i, (doc, meta) in enumerate(zip(documents, metadata))
        ][:top_k]

    try:
        pairs = [[query, doc] for doc in documents]
        scores = model.predict(pairs)

        results = []
        for i, (doc, meta) in enumerate(zip(documents, metadata)):
            score = float(scores[i])
            results.append({
                "document": doc,
                "score": score,
                "metadata": meta or {}
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    except Exception:
        return [
            {"document": doc, "score": 1.0 / (i + 1), "metadata": meta or {}}
            for i, (doc, meta) in enumerate(zip(documents, metadata))
        ][:top_k]