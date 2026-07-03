"""
Document Service - Orchestrates document processing and query answering.
"""

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

from app.agents.workflow import process_document
from app.agents.verification_agent import verify_answer
from app.rag.hybrid_rag import answer_query
from app.rag.graph_retriever import graph_search, graph_search_by_disease, delete_patient_from_graph
from app.services.patient_memory import (
    get_patient_history,
    get_patient_summary,
    get_patient_timeline,
    get_patient_trends,
    get_all_patients,
    delete_patient_from_memory,
)
from app.core.chroma_db import delete_by_metadata

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def upload_and_process(
    file_bytes: bytes,
    filename: str,
    patient_name: Optional[str] = None,
    skip_verification: bool = True
) -> Dict[str, Any]:
    """
    Save uploaded file and process through the pipeline.

    Args:
        file_bytes: Raw file bytes.
        filename: Original filename.
        patient_name: Optional patient name override.
        skip_verification: If True, skip Verification Agent for faster processing.

    Returns:
        Processing result dict.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_filename = f"{timestamp}_{filename}"
    file_path = UPLOAD_DIR / safe_filename

    with open(str(file_path), "wb") as f:
        f.write(file_bytes)

    result = process_document(str(file_path), patient_name, skip_verification=skip_verification)
    return result


async def upload_and_process_async(
    file_bytes: bytes,
    filename: str,
    patient_name: Optional[str] = None,
    skip_verification: bool = True
) -> Dict[str, Any]:
    """Async wrapper for upload_and_process."""
    import asyncio
    return await asyncio.to_thread(upload_and_process, file_bytes, filename, patient_name, skip_verification)


async def answer_question(question: str, patient: str) -> Dict[str, Any]:
    """
    Answer a clinical question using Hybrid Graph RAG with verification.

    Args:
        question: The clinical question.
        patient: Patient name.

    Returns:
        Dict with answer, verification, and sources.
    """
    rag_result = await answer_query(question, patient)

    answer = rag_result.get("answer", "")
    sources = rag_result.get("sources", [])
    retrieved_context = rag_result.get("retrieved_context", "")
    graph_data = rag_result.get("graph_data", [])

    verification = verify_answer(
        answer=answer,
        question=question,
        context=retrieved_context,
        sources=sources,
        graph_data=graph_data,
    )

    return {
        "question": question,
        "patient": patient,
        "answer": answer,
        "sources": sources,
        "verification": verification,
        "rag_details": rag_result
    }


def get_patient_data(patient: str) -> Dict[str, Any]:
    """
    Get comprehensive patient data from all sources.

    Args:
        patient: Patient name.

    Returns:
        Dict with graph data, history, summary, and trends.
    """
    graph_data = graph_search(patient)
    history = get_patient_history(patient)
    summary = get_patient_summary(patient)
    trends = get_patient_trends(patient)
    timeline = get_patient_timeline(patient)

    return {
        "patient": patient,
        "graph_data": graph_data,
        "history": history,
        "summary": summary,
        "trends": trends,
        "timeline": timeline
    }


def list_patients() -> Dict[str, Any]:
    """Get list of all patients and their summaries."""
    patients = get_all_patients()
    summaries = {}
    for p in patients:
        summaries[p] = get_patient_summary(p)
    return {"patients": patients, "summaries": summaries}


def delete_patient_document(patient: str, document_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Delete a patient's document from ALL data stores for consistency.

    Cleans up:
    1. Uploads directory (file system)
    2. ChromaDB (vector embeddings)
    3. Neo4j (graph nodes and relationships)
    4. Redis Patient Memory (patient, visits, entities, trends)

    Args:
        patient: Patient name.
        document_id: Optional specific document ID to delete. If None, deletes all.

    Returns:
        Dict with deletion status per store.
    """
    results = {
        "status": "success",
        "patient": patient,
        "deleted_files": 0,
        "chromadb_deleted": False,
        "neo4j_deleted": False,
        "memory_deleted": False,
        "errors": []
    }

    # 1. Delete from uploads directory
    deleted_files = 0
    for f in UPLOAD_DIR.iterdir():
        if f.is_file() and patient.lower() in f.name.lower():
            try:
                f.unlink()
                deleted_files += 1
            except Exception as e:
                results["errors"].append(f"Failed to delete file {f.name}: {str(e)}")

    results["deleted_files"] = deleted_files

    # 2. Delete from ChromaDB (vector store)
    try:
        chroma_result = delete_by_metadata({"patient": patient})
        results["chromadb_deleted"] = chroma_result
    except Exception as e:
        results["errors"].append(f"Failed to delete patient '{patient}' from ChromaDB: {str(e)}")

    # 3. Delete from Neo4j graph
    try:
        neo4j_result = delete_patient_from_graph(patient)
        results["neo4j_deleted"] = neo4j_result
    except Exception as e:
        results["errors"].append(f"Failed to delete patient '{patient}' from Neo4j: {str(e)}")

    # 4. Delete from Redis Patient Memory
    try:
        memory_result = delete_patient_from_memory(patient)
        results["memory_deleted"] = memory_result
    except Exception as e:
        results["errors"].append(f"Failed to delete patient '{patient}' from memory: {str(e)}")

    all_success = (
        results["chromadb_deleted"]
        and results["neo4j_deleted"]
        and results["memory_deleted"]
    )
    results["status"] = "success" if all_success else "partial"

    parts = [f"Deleted {deleted_files} file(s) from uploads"]
    parts.append(f"ChromaDB: {'✓' if results['chromadb_deleted'] else '✗'}")
    parts.append(f"Neo4j: {'✓' if results['neo4j_deleted'] else '✗'}")
    parts.append(f"Memory: {'✓' if results['memory_deleted'] else '✗'}")
    results["message"] = f"Deletion for '{patient}': " + " | ".join(parts)

    return results