from langchain_core.tools import tool

from app.services.query_service import execute_cypher_query


@tool
def query_neo4j(query: str) -> list:
    """
    Execute a Cypher query against the Neo4j knowledge graph
    and return the retrieved records.
    """
    return execute_cypher_query(query)