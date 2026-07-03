"""
Graph Retriever - Semantic Cypher traversal of Neo4j knowledge graph.
"""

from typing import List, Any, Dict, Optional
from pydantic import BaseModel, Field

from app.core.neo4j_db import run_query


class GraphRelationship(BaseModel):
    """A single relationship from the Neo4j knowledge graph."""

    patient_name: str = ""
    relationship: str = "RELATED_TO"
    node_labels: List[str] = Field(default_factory=list)
    target_name: Optional[str] = None
    value: Optional[str] = None
    recorded_at: Optional[str] = None


class GraphSearchResult(BaseModel):
    """Structured result of a graph search operation."""

    relationships: List[GraphRelationship] = Field(default_factory=list)
    patient_found: bool = False
    search_method: str = "exact"  # exact | broad | fallback | none

    @property
    def relationship_count(self) -> int:
        return len(self.relationships)

    def has_data(self) -> bool:
        return len(self.relationships) > 0


class DiseaseSearchResult(BaseModel):
    """Result for disease-based graph search."""

    patient: str = ""
    disease: str = ""
    medications: List[str] = Field(default_factory=list)


class MedicationInteractionResult(BaseModel):
    """Result for medication interaction search."""

    patient: str = ""
    co_medication: str = ""
    frequency: int = 0


def _to_graph_relationships(records: List[Any]) -> List[GraphRelationship]:
    """Convert Neo4j records to GraphRelationship objects."""
    relationships = []
    for record in records:
        try:
            rel = GraphRelationship(
                patient_name=str(record.get("patient_name", "") or ""),
                relationship=str(record.get("relationship", "RELATED_TO") or "RELATED_TO"),
                node_labels=list(record.get("node_labels", []) or []),
                target_name=str(record.get("target_name", "") or ""),
                value=str(record.get("value", "")) if record.get("value") else None,
                recorded_at=str(record.get("recorded_at", "")) if record.get("recorded_at") else None,
            )
            relationships.append(rel)
        except Exception:
            pass
    return relationships


def graph_search(patient: str) -> GraphSearchResult:
    """
    Retrieve all relationships for a given patient from Neo4j.

    Args:
        patient: Patient name to search for.

    Returns:
        GraphSearchResult with typed relationships.
    """
    if not patient or not patient.strip():
        return GraphSearchResult(search_method="none")

    patient = patient.strip()

    try:
        query = """
        MATCH (p:Patient)
        WHERE toLower(p.name) CONTAINS toLower($name)
        OPTIONAL MATCH (p)-[r]->(n)
        RETURN p.name AS patient_name,
               type(r) AS relationship,
               labels(n) AS node_labels,
               n.name AS target_name,
               r.value AS value,
               r.recorded_at AS recorded_at
        ORDER BY relationship
        """

        result = run_query(query, {"name": patient})
        relationships = _to_graph_relationships(result)

        if relationships:
            return GraphSearchResult(
                relationships=relationships,
                patient_found=True,
                search_method="exact"
            )

        broad_query = """
        MATCH (p:Patient)
        WHERE toLower(p.name) CONTAINS toLower($name)
        RETURN p.name AS patient_name, p.created_at AS created_at
        LIMIT 5
        """
        broad_result = run_query(broad_query, {"name": patient[:3]})
        broad_patients = [r.get("patient_name", "") for r in broad_result]

        if broad_patients:
            first_match = broad_patients[0] or patient
            query2 = """
            MATCH (p:Patient {name: $name})-[r]->(n)
            RETURN p.name AS patient_name,
                   type(r) AS relationship,
                   labels(n) AS node_labels,
                   n.name AS target_name,
                   r.value AS value
            LIMIT 20
            """
            result2 = run_query(query2, {"name": first_match})
            relationships2 = _to_graph_relationships(result2)
            if relationships2:
                return GraphSearchResult(
                    relationships=relationships2,
                    patient_found=True,
                    search_method="broad"
                )

        fallback_query = """
        MATCH (p:Patient)-[r]->(n)
        RETURN p.name AS patient_name,
               type(r) AS relationship,
               labels(n) AS node_labels,
               n.name AS target_name,
               r.value AS value
        LIMIT 30
        """
        fallback_result = run_query(fallback_query)
        fallback_relationships = _to_graph_relationships(fallback_result)

        if fallback_relationships:
            return GraphSearchResult(
                relationships=fallback_relationships,
                patient_found=len(fallback_relationships) > 0,
                search_method="fallback"
            )

        return GraphSearchResult(search_method="none")

    except Exception:
        return GraphSearchResult(search_method="none")


def graph_search_by_disease(disease: str) -> List[DiseaseSearchResult]:
    """
    Find patients with a specific disease and their medications.

    Args:
        disease: Disease name to search for.

    Returns:
        List of DiseaseSearchResult.
    """
    if not disease:
        return []

    try:
        query = """
        MATCH (p:Patient)-[:HAS_DISEASE]->(d:Disease)
        WHERE toLower(d.name) CONTAINS toLower($disease)
        OPTIONAL MATCH (p)-[:TAKES]->(m:Medication)
        RETURN p.name AS patient, d.name AS disease, collect(DISTINCT m.name) AS medications
        LIMIT 10
        """
        result = run_query(query, {"disease": disease})
        records = []
        for record in result:
            records.append(DiseaseSearchResult(
                patient=str(record.get("patient", "")),
                disease=str(record.get("disease", "")),
                medications=list(record.get("medications", []) or []),
            ))
        return records

    except Exception:
        return []


def graph_search_medication_interactions(medication: str) -> List[MedicationInteractionResult]:
    """
    Find potential medication interactions via shared patients.

    Args:
        medication: Medication name to check.

    Returns:
        List of MedicationInteractionResult.
    """
    if not medication:
        return []

    try:
        query = """
        MATCH (p:Patient)-[:TAKES]->(m1:Medication {name: $med})
        MATCH (p)-[:TAKES]->(m2:Medication)
        WHERE m2.name <> $med
        RETURN p.name AS patient, m2.name AS co_medication, count(*) AS frequency
        ORDER BY frequency DESC
        LIMIT 10
        """
        result = run_query(query, {"med": medication})
        records = []
        for record in result:
            records.append(MedicationInteractionResult(
                patient=str(record.get("patient", "")),
                co_medication=str(record.get("co_medication", "")),
                frequency=int(record.get("frequency", 0)),
            ))
        return records

    except Exception:
        return []


def delete_patient_from_graph(patient: str) -> bool:
    """
    Delete a patient and all their relationships from Neo4j.

    Args:
        patient: Patient name to delete.

    Returns:
        True if successful, False otherwise.
    """
    if not patient or not patient.strip():
        return False

    try:
        query = """
        MATCH (p:Patient)
        WHERE toLower(p.name) CONTAINS toLower($name)
        DETACH DELETE p
        """
        run_query(query, {"name": patient.strip()})
        return True
    except Exception:
        return False