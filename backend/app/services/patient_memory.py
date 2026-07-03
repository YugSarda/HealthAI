"""
Longitudinal Patient Memory Store.

Redis-backed persistent memory that tracks patient history over time.
Supports temporal queries, trend analysis, and visit history.

Data Structures:
- Hash: patient:{name} -> {created_at, visit_count}
- Sorted Set: patient:{name}:visits -> {visit_id: timestamp}
- Hash: patient:{name}:visit:{visit_id} -> {visit_date, summary, document_source}
- Set: patient:{name}:entities:{entity_type} -> {entity_value, ...}
- Sorted Set: patient:{name}:lab_trends -> {metric:value:timestamp}
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Optional, Any

from app.core.redis_cache import get_redis


def _r():
    return get_redis()


def _now_ts() -> float:
    return time.time()


def _visit_id(patient: str, visit_date: str) -> str:
    return f"{visit_date}_{int(_now_ts() * 1000000)}"


def store_patient_history(patient: str, data: dict) -> None:
    """
    Store patient visit data with extracted entities.

    Args:
        patient: Patient name.
        data: Dict with entities, summary, source_path, etc.
    """
    if not patient or not patient.strip():
        return

    patient = patient.strip()
    r = _r()
    now = datetime.now()
    visit_date = data.get("visit_date", now.strftime("%Y-%m-%d"))
    vid = _visit_id(patient, visit_date)

    # Create/update patient hash
    r.hset(f"patient:{patient}", mapping={
        "created_at": r.hget(f"patient:{patient}", "created_at") or now.isoformat(),
        "last_visit": visit_date,
    })

    # Store visit
    summary = data.get("summary", "")
    source = data.get("source_path", "")
    r.hset(f"patient:{patient}:visit:{vid}", mapping={
        "visit_date": visit_date,
        "summary": (summary[:500] if summary else ""),
        "document_source": source,
        "created_at": now.isoformat(),
    })

    # Add visit to sorted set (score = epoch for temporal ordering)
    r.zadd(f"patient:{patient}:visits", {vid: _now_ts()})

    # Store entities
    entities = data.get("entities", {})
    if isinstance(entities, dict):
        entity_types = [
            "diseases", "symptoms", "medications", "lab_tests",
            "procedures", "findings", "doctor_notes", "dates"
        ]
        for entity_type in entity_types:
            values = entities.get(entity_type, [])
            if isinstance(values, list):
                for value in values:
                    if value and isinstance(value, str) and value.strip():
                        r.sadd(f"patient:{patient}:entities:{entity_type}", value.strip())

    # Store lab trends
    lab_tests = entities.get("lab_tests", []) if isinstance(entities, dict) else []
    if isinstance(lab_tests, list):
        for lab in lab_tests:
            if isinstance(lab, str) and ":" in lab:
                parts = lab.split(":", 1)
                metric_name = parts[0].strip()
                metric_value = parts[1].strip()
                trend_key = f"{metric_name}:{metric_value}:{visit_date}"
                r.zadd(f"patient:{patient}:lab_trends", {trend_key: _now_ts()})


def get_patient_history(patient: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Retrieve patient visit history.

    Args:
        patient: Patient name.
        limit: Max number of visits to return.

    Returns:
        List of visit dicts with entities.
    """
    if not patient or not patient.strip():
        return []

    patient = patient.strip()
    r = _r()

    if not r.exists(f"patient:{patient}"):
        return []

    # Get visits from sorted set (most recent first)
    visit_ids = r.zrevrange(f"patient:{patient}:visits", 0, limit - 1)

    history = []
    for vid in visit_ids:
        visit_data = r.hgetall(f"patient:{patient}:visit:{vid}")
        if not visit_data:
            continue

        visit_dict = {
            "visit_id": vid,
            "visit_date": visit_data.get("visit_date", ""),
            "summary": visit_data.get("summary", ""),
            "document_source": visit_data.get("document_source", ""),
            "created_at": visit_data.get("created_at", ""),
            "entities": {
                "diseases": [],
                "symptoms": [],
                "medications": [],
                "lab_tests": [],
                "procedures": [],
                "findings": [],
                "doctor_notes": [],
                "dates": [],
            }
        }

        # Get entities for this patient
        for entity_type in visit_dict["entities"]:
            values = r.smembers(f"patient:{patient}:entities:{entity_type}")
            visit_dict["entities"][entity_type] = sorted(values) if values else []

        history.append(visit_dict)

    return history


def get_patient_timeline(patient: str) -> List[Dict[str, Any]]:
    """
    Get a chronological timeline of all patient events.

    Args:
        patient: Patient name.

    Returns:
        List of timeline events sorted by date.
    """
    history = get_patient_history(patient, limit=50)
    timeline = []

    for visit in history:
        timeline.append({
            "date": visit["visit_date"],
            "type": "visit",
            "description": visit["summary"] or f"Visit on {visit['visit_date']}",
            "details": visit,
        })

        for entity_type, values in visit["entities"].items():
            for value in values:
                timeline.append({
                    "date": visit["visit_date"],
                    "type": entity_type,
                    "description": f"{entity_type.title()}: {value}",
                    "details": {"type": entity_type, "value": value},
                })

    timeline.sort(key=lambda x: x["date"], reverse=True)
    return timeline


def get_patient_trends(patient: str, metric_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Get lab trend data for a patient.

    Args:
        patient: Patient name.
        metric_name: Optional filter for specific metric.

    Returns:
        List of trend data points.
    """
    if not patient or not patient.strip():
        return []

    patient = patient.strip()
    r = _r()

    if not r.exists(f"patient:{patient}"):
        return []

    trends = []
    trend_entries = r.zrange(f"patient:{patient}:lab_trends", 0, -1)

    for entry in trend_entries:
        # Format: metric_name:metric_value:recorded_date
        parts = entry.split(":", 2)
        if len(parts) == 3:
            metric, value, date = parts
            if metric_name and metric != metric_name:
                continue
            trends.append({
                "metric_name": metric,
                "metric_value": value,
                "recorded_date": date,
            })

    return trends


def get_all_patients() -> List[str]:
    """Get list of all patients in memory."""
    r = _r()
    cursor = 0
    patients = set()
    while True:
        cursor, keys = r.scan(cursor, match="patient:*", count=100)
        for key in keys:
            # Split only on first colon to isolate patient name
            parts = key.split(":", 1)
            if len(parts) == 2 and ":" not in parts[1]:
                patients.add(parts[1])
        if cursor == 0:
            break
    return sorted(patients)


def delete_patient_from_memory(patient: str) -> bool:
    """
    Delete a patient and all associated data from the memory store.

    Args:
        patient: Patient name to delete.

    Returns:
        True if successful, False otherwise.
    """
    if not patient or not patient.strip():
        return False

    patient = patient.strip()
    r = _r()

    if not r.exists(f"patient:{patient}"):
        return False

    try:
        # Get all visit IDs
        visit_ids = r.zrange(f"patient:{patient}:visits", 0, -1)

        # Delete visit hashes
        for vid in visit_ids:
            r.delete(f"patient:{patient}:visit:{vid}")

        # Delete visits sorted set
        r.delete(f"patient:{patient}:visits")

        # Delete entity sets
        entity_types = [
            "diseases", "symptoms", "medications", "lab_tests",
            "procedures", "findings", "doctor_notes", "dates",
        ]
        for entity_type in entity_types:
            r.delete(f"patient:{patient}:entities:{entity_type}")

        # Delete lab trends
        r.delete(f"patient:{patient}:lab_trends")

        # Delete patient hash
        r.delete(f"patient:{patient}")

        return True
    except Exception:
        return False


def get_patient_summary(patient: str) -> Dict[str, Any]:
    """
    Get a comprehensive summary of a patient's medical history.

    Args:
        patient: Patient name.

    Returns:
        Dict with summary statistics including all entity types.
    """
    history = get_patient_history(patient, limit=50)

    all_diseases = set()
    all_symptoms = set()
    all_medications = set()
    all_labs = set()
    all_procedures = set()
    all_findings = set()
    all_notes = set()
    visit_count = len(history)

    for visit in history:
        for d in visit["entities"].get("diseases", []):
            all_diseases.add(d)
        for s in visit["entities"].get("symptoms", []):
            all_symptoms.add(s)
        for m in visit["entities"].get("medications", []):
            all_medications.add(m)
        for l in visit["entities"].get("lab_tests", []):
            all_labs.add(l)
        for p in visit["entities"].get("procedures", []):
            all_procedures.add(p)
        for f in visit["entities"].get("findings", []):
            all_findings.add(f)
        for n in visit["entities"].get("doctor_notes", []):
            all_notes.add(n)

    return {
        "patient_name": patient,
        "total_visits": visit_count,
        "unique_diseases": list(all_diseases),
        "unique_symptoms": list(all_symptoms),
        "unique_medications": list(all_medications),
        "unique_lab_tests": list(all_labs),
        "unique_procedures": list(all_procedures),
        "unique_findings": list(all_findings),
        "unique_doctor_notes": list(all_notes),
        "first_visit": history[-1]["visit_date"] if history else None,
        "last_visit": history[0]["visit_date"] if history else None,
    }