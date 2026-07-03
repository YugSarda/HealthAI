"""
Query Route - Handles clinical question answering with Hybrid Graph RAG.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.document_service import answer_question

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    patient: str


@router.post("/query")
async def query(request: QueryRequest):
    """
    Answer a clinical question using Hybrid Graph RAG.

    Args:
        request: QueryRequest with question and patient name.

    Returns:
        Dict with answer, verification, and explanation.
    """
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    if not request.patient or not request.patient.strip():
        raise HTTPException(status_code=400, detail="Patient name is required")

    result = await answer_question(request.question, request.patient)
    return result


class PatientSearchRequest(BaseModel):
    query: str


@router.post("/patients/search")
async def search_patients(request: PatientSearchRequest):
    """
    Search for patients by name (autocomplete).

    Args:
        request: PatientSearchRequest with query string.

    Returns:
        List of matching patients.
    """
    if not request.query or not request.query.strip():
        return {"patients": []}

    from app.services.patient_memory import get_all_patients
    all_patients = get_all_patients()

    q = request.query.lower().strip()
    matches = [p for p in all_patients if q in p.lower()]

    return {"patients": matches, "total": len(matches)}