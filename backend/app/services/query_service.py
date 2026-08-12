from app.database.neo4j import get_driver


def execute_cypher_query(query: str):
    driver = get_driver()

    try:
        with driver.session() as session:
            result = session.run(query)
            return [record.data() for record in result]

    except Exception as e:
        raise Exception("Invalid Cypher query.") from e


def get_neo4j_schema():
    driver = get_driver()

    with driver.session() as session:

        # Get all node labels
        labels_result = session.run("CALL db.labels()")
        labels = [record["label"] for record in labels_result]

        # Get all relationship types
        relationships_result = session.run(
            "CALL db.relationshipTypes()"
        )
        relationships = [
            record["relationshipType"]
            for record in relationships_result
        ]

        # Get all property keys
        properties_result = session.run(
            "CALL db.propertyKeys()"
        )
        properties = [
            record["propertyKey"]
            for record in properties_result
        ]

        # Get properties for each node label
        label_properties = {}

        for label in labels:
            query = f"""
            MATCH (n:`{label}`)
            RETURN DISTINCT keys(n) AS properties
            LIMIT 100
            """

            result = session.run(query)

            property_set = set()

            for record in result:
                property_set.update(record["properties"])

            label_properties[label] = sorted(property_set)

        # Get actual relationship patterns
        relationship_patterns_result = session.run(
            """
            MATCH (source)-[r]->(target)
            RETURN DISTINCT
                labels(source) AS source_labels,
                type(r) AS relationship,
                labels(target) AS target_labels
            ORDER BY relationship
            """
        )

        relationship_patterns = []

        for record in relationship_patterns_result:
            source_labels = record["source_labels"]
            relationship = record["relationship"]
            target_labels = record["target_labels"]

            for source_label in source_labels:
                for target_label in target_labels:
                    relationship_patterns.append(
                        {
                            "source": source_label,
                            "relationship": relationship,
                            "target": target_label,
                        }
                    )

    return {
        "labels": labels,
        "relationships": relationships,
        "properties": properties,
        "label_properties": label_properties,
        "relationship_patterns": relationship_patterns,
    }


def build_tool_description():
    schema = get_neo4j_schema()

    # Labels
    labels = "\n".join(
        f"<label>{label}</label>"
        for label in schema["labels"]
    )

    # Properties grouped by label
    node_structure = []

    for label, properties in schema["label_properties"].items():
        property_list = "\n".join(
            f"        <property>{prop}</property>"
            for prop in properties
        )

        node_structure.append(
            f"""
    <node>
        <label>{label}</label>
        <properties>
{property_list}
        </properties>
    </node>
"""
        )

    node_structure = "\n".join(node_structure)

    # Relationship patterns
    relationship_patterns = "\n".join(
        f"""
    <pattern>
        (:{pattern["source"]})
        -[:{pattern["relationship"]}]->
        (:{pattern["target"]})
    </pattern>
"""
        for pattern in schema["relationship_patterns"]
    )

    return f"""
<knowledge_graph>

    <purpose>
        Execute read-only Cypher queries against the MediGraph-AI
        medical knowledge graph.
    </purpose>

    <schema>

        <labels>
            {labels}
        </labels>

        <node_structure>
            {node_structure}
        </node_structure>

        <relationship_patterns>
            {relationship_patterns}
        </relationship_patterns>

    </schema>

    <cypher_rules>

        <rule>
            Generate only read-only Cypher queries.
        </rule>

        <rule>
            Use only labels, properties, and relationship patterns
            listed in the schema.
        </rule>

        <rule>
            Do not invent database entities, properties,
            or relationships.
        </rule>

        <rule>
            Relationship direction is mandatory.
            Never reverse or change the direction of a relationship.
        </rule>

        <rule>
            Always use relationship patterns exactly as they
            appear in the schema.
        </rule>

        <rule>
            For drug side effects, use:
            (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
        </rule>

        <rule>
            Relationships must be written inside MATCH or OPTIONAL MATCH
            patterns. Never write a relationship pattern such as
            d-[:HAS_SIDE_EFFECT]->(s) inside a WHERE clause.
        </rule>

        <rule>
            Use valid Cypher syntax. Node labels must use a normal colon,
            for example (d:Drug), never (d\:Drug).
            Do not escape the colon between a variable and a label.
        </rule>

        <rule>
            Relationship types must also use a normal colon,
            for example [:HAS_SIDE_EFFECT], never [\:HAS_SIDE_EFFECT].
        </rule>

        <rule>
            When retrieving side effects of a drug, start from the
            Drug node and traverse HAS_SIDE_EFFECT toward the
            SideEffect node.
        </rule>

        <rule>
            When a user's symptom description does not exactly
            match a graph property value, use relevant
            case-insensitive keyword matching against the
            available SideEffect properties.
        </rule>

        <rule>
            Use toLower() with CONTAINS for simple case-insensitive
            keyword matching when appropriate.
        </rule>

        <rule>
            When using OR conditions together with other conditions,
            always use parentheses to make the logical grouping explicit.
        </rule>

        <rule>
            Prefer LIMIT 100 for queries that may return many results.
        </rule>

    </cypher_rules>

    <valid_examples>

        <example>
            User asks for side effects of a drug.
        </example>

        <cypher>
            MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
            WHERE toLower(d.name) = 'panadol'
            RETURN s.preferred_name, s.synonyms, s.umls_id, s.umls_meddra
            LIMIT 100
        </cypher>

        <example>
            User asks whether a drug is associated with dizziness
            or vomiting.
        </example>

        <cypher>
            MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
            WHERE toLower(d.name) = 'panadol'
              AND (
                  toLower(s.preferred_name) CONTAINS 'dizziness'
                  OR toLower(s.preferred_name) CONTAINS 'vomiting'
              )
            RETURN s.preferred_name, s.synonyms, s.umls_id, s.umls_meddra
            LIMIT 100
        </cypher>

    </valid_examples>

    <invalid_examples>

        <example>
            Never generate:
            MATCH (d\:Drug), (s\:SideEffect)
        </example>

        <example>
            Never generate:
            WHERE d-[:HAS_SIDE_EFFECT]->(s)
        </example>

        <example>
            Never generate:
            WHERE d-[:HAS_SIDE_EFFECT]->(s)
            AND s.preferred_name = 'dizziness'
        </example>

    </invalid_examples>

</knowledge_graph>
"""

