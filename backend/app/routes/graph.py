"""
Graph Route - Exposes Neo4j knowledge graph data and patient history.
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from app.services.document_service import get_patient_data, list_patients
from app.rag.graph_retriever import graph_search_by_disease, graph_search_medication_interactions

router = APIRouter()


@router.get("/graph/patient")
async def patient_graph(patient: str = Query(..., description="Patient name")):
    """
    Get comprehensive patient data from graph + memory.

    Args:
        patient: Patient name.

    Returns:
        Dict with graph data, history, summary, trends, timeline.
    """
    if not patient or not patient.strip():
        raise HTTPException(status_code=400, detail="Patient name is required")

    return get_patient_data(patient)


@router.get("/graph/disease")
async def disease_graph(disease: str = Query(..., description="Disease name")):
    """
    Find patients with a specific disease.

    Args:
        disease: Disease name.

    Returns:
        List of patients with that disease.
    """
    if not disease or not disease.strip():
        raise HTTPException(status_code=400, detail="Disease name is required")

    results = graph_search_by_disease(disease)
    return {"disease": disease, "patients": results}


@router.get("/graph/medication")
async def medication_graph(medication: str = Query(..., description="Medication name")):
    """
    Find potential medication interactions.

    Args:
        medication: Medication name.

    Returns:
        List of co-prescribed medications.
    """
    if not medication or not medication.strip():
        raise HTTPException(status_code=400, detail="Medication name is required")

    results = graph_search_medication_interactions(medication)
    return {"medication": medication, "interactions": results}


@router.get("/graph/patients")
async def all_patients():
    """
    Get list of all patients and their summaries.

    Returns:
        Dict with patients and summaries.
    """
    return list_patients()