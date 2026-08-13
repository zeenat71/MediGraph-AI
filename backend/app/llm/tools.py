from langchain_core.tools import tool

from app.services.query_service import execute_cypher_query
from app.graphrag.retriever import get_rag_retriever


@tool
def query_neo4j(query: str) -> list:
    """
    Execute a Cypher query against the Neo4j knowledge graph
    and return the retrieved records.
    """
    return execute_cypher_query(query)


@tool
def fetch_similar_queries(query: str) -> list:
    """
    Retrieve similar biomedical questions and their
    corresponding Cypher query examples from the SIDER
    knowledge bank.
    """
    retriever = get_rag_retriever()

    return retriever.fetch_similar_queries(
        query=query,
        top_k=3,
    )