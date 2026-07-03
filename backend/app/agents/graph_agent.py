"""
Graph Agent - Updates Neo4j knowledge graph with extracted patient entities.
"""

from app.core.neo4j_db import run_query


def update_graph(data: dict) -> None:
    """
    Update Neo4j graph with extracted patient entities.

    Creates/merges Patient, Disease, Medication, LabTest, Finding, Procedure, Visit nodes
    with relationships. Also stores visit timestamps for longitudinal tracking.

    Args:
        data: Dictionary containing patient_name, diseases, symptoms, medications,
              lab_tests, procedures, findings, doctor_notes, dates.
    """
    if not isinstance(data, dict):
        return

    patient = data.get("patient_name", "Unknown")
    diseases = data.get("diseases", [])
    symptoms = data.get("symptoms", [])
    medications = data.get("medications", [])
    lab_tests = data.get("lab_tests", [])
    procedures = data.get("procedures", [])
    findings = data.get("findings", [])
    doctor_notes = data.get("doctor_notes", [])
    dates = data.get("dates", [])

    try:
        run_query(
            """
            MERGE (p:Patient {name: $name})
            ON CREATE SET p.created_at = datetime()
            ON MATCH SET p.last_updated = datetime()
            """,
            {"name": patient}
        )

        for disease in diseases:
            if disease and isinstance(disease, str) and disease.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (d:Disease {name: $disease})
                    MERGE (p)-[:HAS_DISEASE {diagnosed_at: datetime()}]->(d)
                    """,
                    {"patient": patient, "disease": disease.strip()}
                )

        for symptom in symptoms:
            if symptom and isinstance(symptom, str) and symptom.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (s:Symptom {name: $symptom})
                    MERGE (p)-[:HAS_SYMPTOM {reported_at: datetime()}]->(s)
                    """,
                    {"patient": patient, "symptom": symptom.strip()}
                )

        for med in medications:
            if med and isinstance(med, str) and med.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (m:Medication {name: $med})
                    MERGE (p)-[:TAKES {prescribed_at: datetime()}]->(m)
                    """,
                    {"patient": patient, "med": med.strip()}
                )

        for lab in lab_tests:
            if lab and isinstance(lab, str) and lab.strip():
                lab_name = lab
                lab_value = ""
                if ":" in lab:
                    parts = lab.split(":", 1)
                    lab_name = parts[0].strip()
                    lab_value = parts[1].strip()
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (l:LabTest {name: $lab_name})
                    ON CREATE SET l.name = $lab_name
                    MERGE (p)-[:HAS_LAB {value: $lab_value, recorded_at: datetime()}]->(l)
                    """,
                    {"patient": patient, "lab_name": lab_name, "lab_value": lab_value}
                )

        for procedure in procedures:
            if procedure and isinstance(procedure, str) and procedure.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (pr:Procedure {name: $procedure})
                    MERGE (p)-[:HAD_PROCEDURE {performed_at: datetime()}]->(pr)
                    """,
                    {"patient": patient, "procedure": procedure.strip()}
                )

        for finding in findings:
            if finding and isinstance(finding, str) and finding.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (f:Finding {name: $finding})
                    MERGE (p)-[:HAS_FINDING {observed_at: datetime()}]->(f)
                    """,
                    {"patient": patient, "finding": finding.strip()}
                )

        for note in doctor_notes:
            if note and isinstance(note, str) and note.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (f:Finding {name: $note, type: 'doctor_note'})
                    MERGE (p)-[:HAS_FINDING {observed_at: datetime(), type: 'doctor_note'}]->(f)
                    """,
                    {"patient": patient, "note": note.strip()}
                )

        for date_str in dates:
            if date_str and isinstance(date_str, str) and date_str.strip():
                run_query(
                    """
                    MATCH (p:Patient {name: $patient})
                    MERGE (v:Visit {date: $date})
                    MERGE (p)-[:HAD_VISIT]->(v)
                    """,
                    {"patient": patient, "date": date_str.strip()}
                )
    except Exception:
        pass