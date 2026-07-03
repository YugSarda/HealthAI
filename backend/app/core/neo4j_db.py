from neo4j import GraphDatabase
from app.core.config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)


def run_query(query: str, params: dict = None):
    """
    Execute a Cypher query against Neo4j with error handling.

    Args:
        query: Cypher query string.
        params: Optional dict of query parameters.

    Returns:
        Query result (list of records) or empty list on failure.
    """
    try:
        with driver.session() as session:
            result = session.run(query, params or {})
            records = list(result)
            return records
    except Exception:
        return []