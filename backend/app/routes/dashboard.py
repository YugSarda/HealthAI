"""
Dashboard Route - Provides system health and statistics.
"""

from fastapi import APIRouter
from typing import Dict, Any

from app.services.patient_memory import get_all_patients

router = APIRouter()


@router.get("/dashboard")
async def dashboard():
    """
    Get system dashboard data.

    Returns:
        Dict with system stats.
    """
    patients = get_all_patients()

    total_visits = 0
    from app.services.patient_memory import get_patient_summary
    for p in patients:
        summary = get_patient_summary(p)
        total_visits += summary.get("total_visits", 0)

    return {
        "total_patients": len(patients),
        "total_visits": total_visits,
        "patients": patients,
        "system_status": "healthy"
    }