from app.database.neo4j import get_driver


def execute_cypher_query(query: str):
    driver = get_driver()

    try:
        with driver.session() as session:
            result = session.run(query)
            return [record.data() for record in result]

    except Exception as e:
        raise Exception("Invalid Cypher query.") from e