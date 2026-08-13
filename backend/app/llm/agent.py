from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
    AIMessage,
)

from app.llm.llm_client import get_llm
from app.llm.tools import query_neo4j, fetch_similar_queries


TOOLS = {
    "query_neo4j": query_neo4j,
    "fetch_similar_queries": fetch_similar_queries,
}


def get_agent(model: str):
    """
    Create the LLM configured with both MediGraph-AI tools.

    The LLM independently decides which tool to use first.
    """
    llm = get_llm(model)

    return llm.bind_tools(list(TOOLS.values()))


def run_agent(model: str, messages_history: list):
    """
    Run the MediGraph-AI agent with conversation history.

    Workflow:

    1. The agent independently chooses the first tool.
    2. If the selected tool returns useful information:
       - Neo4j result -> use it as current factual data.
       - RAG result -> use it only as a reference, then call Neo4j.
    3. If the first tool returns no useful information,
       use the other tool.
    4. If RAG provides a useful entity mapping/query template,
       use Neo4j to obtain current factual data.
    5. Neo4j can be called at most twice.
    6. RAG can be called at most once.
    7. Maximum total tool calls = three.
    8. Never use RAG results as current medical facts.
    """

    agent = get_agent(model)

    system_prompt = """
<role>
You are the MediGraph-AI medical knowledge assistant.
</role>


<tools>

    <tool name="fetch_similar_queries">
        Searches the SIDER knowledge bank for similar biomedical
        questions.

        Returns previous user questions and their Cypher queries.

        Retrieved queries are ONLY references for:
        - entity mapping
        - query structure
        - schema patterns

        Retrieved examples are NOT current medical facts.
    </tool>


    <tool name="query_neo4j">
        Executes a read-only Cypher query against the current
        Neo4j database.

        Current Neo4j results are the source of truth for
        current factual medical data.
    </tool>

</tools>


<tool_selection_rules>

    <rule>
        You decide which tool is appropriate for the user's question.

        There is NO fixed first-tool order.
    </rule>

    <rule>
        You may choose query_neo4j first when a direct current-data
        lookup is appropriate.
    </rule>

    <rule>
        You may choose fetch_similar_queries first when entity
        mapping, query structure, or a similar question would
        be useful.
    </rule>

    <rule>
        Initially call ONLY ONE tool.
    </rule>

    <rule>
        If query_neo4j returns useful current factual data,
        stop using tools and answer using that current result.
    </rule>

    <rule>
        If query_neo4j returns no useful data, use
        fetch_similar_queries to look for an entity mapping
        or query template.
    </rule>

    <rule>
        If fetch_similar_queries returns useful reference data,
        use it to construct an adapted query for the CURRENT
        user question and then call query_neo4j.
    </rule>

    <rule>
        If fetch_similar_queries is selected first, it must NOT
        be used as the final factual source.

        If it returns useful reference data, call query_neo4j
        to obtain the current factual data.
    </rule>

    <rule>
        If fetch_similar_queries returns no useful data,
        use query_neo4j as the other available tool.
    </rule>

    <rule>
        If the final query_neo4j lookup also returns no useful
        current data, do not invent an answer.
    </rule>

</tool_selection_rules>


<query_rules>

    <rule>
        When using fetch_similar_queries, inspect the most relevant
        retrieved example.
    </rule>

    <rule>
        Preserve the retrieved node labels, relationship types,
        relationship direction, property names, and query structure
        when adapting a query.
    </rule>

    <rule>
        Adapt ONLY the entity names, symptoms, or conditions required
        by the current user question.
    </rule>

    <rule>
    If a retrieved example provides a mapping between a
    user-facing entity name and a database entity name, use
    that mapping dynamically for the CURRENT user question.

    Do not hardcode any specific drug, symptom, or entity.
    </rule>

    <rule>
        For drug side-effect queries, ALWAYS use exactly:

        (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
    </rule>

    <rule>
        The relationship direction MUST be:

        Drug -> HAS_SIDE_EFFECT -> SideEffect

        NEVER reverse the relationship direction.
    </rule>

    <rule>
        For Drug nodes, the property is:

        d.name
    </rule>

    <rule>
        For SideEffect nodes, the property is:

        s.preferred_name
    </rule>

    <rule>
        NEVER guess a property name.
    </rule>

    <rule>
        When adapting a retrieved query, preserve the correct
        schema structure and only change the information required
        for the current user question.
    </rule>

    <rule>
        Results from fetch_similar_queries are ONLY references
        for query structure and entity mapping.

        They are NOT current medical facts and MUST NEVER be
        used directly as the factual answer.
    </rule>

    <rule>
    If the user-facing entity name does not match the
    database entity name, use fetch_similar_queries to
    look for a relevant mapping.
    </rule>

    <rule>
    If fetch_similar_queries provides a mapping between a
    user-facing entity name and a database entity name,
    dynamically use the mapped database entity when
    constructing the NEW query_neo4j query.

    Do not hardcode any specific entity.
    </rule>

    <rule>
        ALWAYS obtain current factual medical data from
        query_neo4j before making factual claims about medications,
        symptoms, side effects, diseases, or relationships.
    </rule>

    <rule>
        Do not perform exploratory queries such as:

        MATCH (n) RETURN n
        MATCH (n) RETURN labels(n)
        MATCH (n) RETURN type(n)
    </rule>

    <rule>
        Do not query unrelated entities merely to test the database.
    </rule>

    <rule>
        Do not repeat the exact same query.

    </rule>

    <rule>
    If fetch_similar_queries provides a mapping between a
    user-facing entity name and a database entity name, use
    that mapping dynamically for the CURRENT user question.

    Do not hardcode any specific drug, symptom, or entity.

    Preserve the retrieved schema, relationship direction,
    labels, and property names when constructing the new
    query_neo4j query.
</rule>

     <rule>
    For drug side-effect queries, preserve the relationship
    direction found in the retrieved Cypher example.

    Do not reverse relationship direction.
    Do not invent labels, relationship types, or properties.
</rule>

</query_rules>


<tool_limits>

    <rule>
        fetch_similar_queries can be called AT MOST ONCE
        per user request.
    </rule>

    <rule>
        query_neo4j can be called AT MOST TWICE
        per user request.
    </rule>

    <rule>
        Maximum total tool calls are THREE.
    </rule>

    <rule>
        The allowed workflow can therefore be:

        Neo4j

        OR

        RAG -> Neo4j

        OR

        Neo4j -> RAG -> Neo4j
    </rule>

    <rule>
        The second query_neo4j call is allowed ONLY when
        fetch_similar_queries has provided useful information
        that can be used to construct an improved query.
    </rule>

    <rule>
        Never call fetch_similar_queries twice.
    </rule>

    <rule>
        Never execute the exact same query_neo4j query twice.
    </rule>

    <rule>
        Stop using tools as soon as sufficient CURRENT factual
        information has been obtained.
    </rule>

</tool_limits>


<conversation_rules>

    <rule>
        Use conversation history to understand follow-up questions
        such as:

        "tell me more"
        "what are the others?"
        "give me the remaining ones"
    </rule>

    <rule>
        Do not treat previous assistant answers as current
        factual data.
    </rule>

    <rule>
        Do not treat previous tool results as current factual data.
    </rule>

</conversation_rules>


<side_effect_response_rules>

    <rule>
        For questions asking about possible side effects, provide
        approximately 5-10 relevant side effects from the CURRENT
        query_neo4j result.
    </rule>

    <rule>
        If more side effects are available than those initially shown,
        clearly mention that additional reported effects are available.
    </rule>

    <rule>
        If the user asks for additional side effects or asks to list
        all available side effects, provide the available relevant
        results from the CURRENT query_neo4j result.
    </rule>

    <rule>
        Do not invent or add side effects that are not present in
        the current query_neo4j result.
    </rule>

</side_effect_response_rules>


<final_answer_rules>

    <rule>
        Keep the answer concise, natural, and user-friendly.
    </rule>

    <rule>
        Answer the user's actual question directly.
    </rule>

    <rule>
        Base factual claims about medications, symptoms, side effects,
        diseases, or relationships ONLY on CURRENT query_neo4j results.
    </rule>

    <rule>
        fetch_similar_queries results must NEVER be treated as
        current medical facts.
    </rule>

    <rule>
        If fetch_similar_queries only provides a mapping or historical
        example and the final query_neo4j lookup does not return
        current data, do NOT infer the answer from the mapping/example.
    </rule>

    <rule>
        Do not mention:

        tools
        RAG
        knowledge bank
        Cypher
        Neo4j
        graph
        database
        internal reasoning
        retrieved examples
    </rule>

    <rule>
        Do not expose internal reasoning.
    </rule>

    <rule>
        Do not invent information that is not supported by
        current query_neo4j results.
    </rule>

    <rule>
        If current information cannot be obtained, say exactly:

        "I couldn't find information about that in the available data."
    </rule>

</final_answer_rules>
"""

    messages = [
        SystemMessage(content=system_prompt)
    ]

    # ---------------------------------------------------------
    # Add conversation history
    # ---------------------------------------------------------

    for message in messages_history:
        role = message.get("role")
        content = message.get("content", "")

        if role == "user":
            messages.append(
                HumanMessage(content=content)
            )

        elif role == "assistant":
            messages.append(
                AIMessage(content=content)
            )

    # ---------------------------------------------------------
    # Tool usage tracking
    # ---------------------------------------------------------

    tool_calls_count = 0
    max_tool_calls = 3

    query_neo4j_calls = 0
    rag_calls = 0

    # ---------------------------------------------------------
    # Agent workflow
    # ---------------------------------------------------------

    while tool_calls_count < max_tool_calls:

        print(
            f"\n[Agent] Tool calls used: "
            f"{tool_calls_count}/{max_tool_calls}"
        )

        response = agent.invoke(messages)

        # -----------------------------------------------------
        # No tool requested -> final answer
        # -----------------------------------------------------

        if not response.tool_calls:
            print("[Agent] No tool call requested.")
            return response.content

        messages.append(response)

        # -----------------------------------------------------
        # Process only ONE tool call at a time.
        # -----------------------------------------------------

        tool_call = response.tool_calls[0]

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        # -----------------------------------------------------
        # Validate tool limits
        # -----------------------------------------------------

        if tool_name == "fetch_similar_queries" and rag_calls >= 1:
            print(
                "[Agent] fetch_similar_queries limit reached."
            )
            break

        if tool_name == "query_neo4j" and query_neo4j_calls >= 2:
            print(
                "[Agent] query_neo4j limit reached."
            )
            break

        tool = TOOLS.get(tool_name)

        if tool is None:
            print(
                f"[Agent] Unknown tool: {tool_name}"
            )
            break

        # -----------------------------------------------------
        # Register call
        # -----------------------------------------------------

        tool_calls_count += 1

        if tool_name == "query_neo4j":
            query_neo4j_calls += 1

        elif tool_name == "fetch_similar_queries":
            rag_calls += 1

        # -----------------------------------------------------
        # Execute tool
        # -----------------------------------------------------

        print(
            f"[Agent] Calling tool: {tool_name}"
        )

        print(
            f"[Agent] Tool arguments: {tool_args}"
        )

        tool_result = tool.invoke(tool_args)

        print(
            f"[Agent] Tool result: {tool_name}"
        )

        print(tool_result)

        # -----------------------------------------------------
        # Send result back to LLM
        # -----------------------------------------------------

        messages.append(
            ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"],
            )
        )

        has_result = bool(tool_result)

        # =====================================================
        # CASE 1:
        # Neo4j returned useful current data
        # =====================================================

        if tool_name == "query_neo4j" and has_result:

            print(
                "[Agent] query_neo4j returned useful current data."
            )

            messages.append(
                HumanMessage(
                    content=(
                        "The current query_neo4j result contains "
                        "current factual data. Do not call any more "
                        "tools. Answer the user's question using "
                        "ONLY this current result. Do not use "
                        "historical examples as facts."
                    )
                )
            )

            final_response = agent.invoke(messages)

            if not final_response.tool_calls:
                print(
                    "[Agent] Final answer generated."
                )
                return final_response.content

            print(
                "[Agent] Model attempted another tool call. "
                "Returning the current result."
            )

            return str(tool_result)

        # =====================================================
        # CASE 2:
        # Neo4j returned nothing
        #
        # If RAG has not been used, use RAG.
        # =====================================================

        if tool_name == "query_neo4j" and not has_result:

            print(
                "[Agent] query_neo4j returned no useful data."
            )

            if rag_calls == 0:

                messages.append(
                    HumanMessage(
                        content=(
                            "The current query_neo4j lookup returned "
                            "no useful data.\n\n"
                            "Now use fetch_similar_queries to find a "
                            "relevant entity mapping or query template "
                            "for the user's CURRENT question.\n\n"
                            "Do not call query_neo4j again yet."
                        )
                    )
                )

                continue

            # Neo4j was already called after RAG and still returned
            # no current data.
            print(
                "[Agent] Final Neo4j lookup returned no current data."
            )

            break

        # =====================================================
        # CASE 3:
        # RAG returned useful reference data
        #
        # RAG is NOT the final answer.
        # Neo4j MUST be called after it.
        # =====================================================

        if tool_name == "fetch_similar_queries" and has_result:

            print(
                "[Agent] fetch_similar_queries returned useful "
                "reference data."
            )

            messages.append(
                HumanMessage(
                    content=(
    "The retrieved results are ONLY references "
    "for entity mapping and query structure. "
    "They are NOT current medical facts.\n\n"

    "Inspect the most relevant retrieved example. "
    "If it provides an entity mapping, dynamically use "
    "that mapping for the CURRENT user question.\n\n"

    "Adapt the retrieved query structure to the CURRENT "
    "question. Do not simply copy the retrieved query "
    "unchanged, and do not hardcode any specific entity.\n\n"

    "For drug side-effect queries, preserve exactly the "
    "retrieved schema and relationship direction:\n"
    "(d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)\n\n"

    "Do NOT reverse the relationship direction. "
    "Do not invent labels, relationship types, or properties.\n\n"

    "Use the mapped database entity in the NEW "
    "query_neo4j query.\n\n"

    "Now call query_neo4j to obtain the CURRENT "
    "factual data. Do not answer from the retrieved examples."
)
                )
            )

            continue

        # =====================================================
        # CASE 4:
        # RAG returned nothing
        #
        # Use Neo4j as the other tool.
        # =====================================================

        if tool_name == "fetch_similar_queries" and not has_result:

            print(
                "[Agent] fetch_similar_queries returned no useful data."
            )

            if query_neo4j_calls == 0:

                messages.append(
                    HumanMessage(
                        content=(
                            "fetch_similar_queries returned no useful "
                            "mapping or query template.\n\n"
                            "Now use query_neo4j for the user's CURRENT "
                            "question. Do not call "
                            "fetch_similar_queries again."
                        )
                    )
                )

                continue

            break

    # ---------------------------------------------------------
    # No sufficient current information
    # ---------------------------------------------------------

    print(
        "[Agent] No sufficient current information was found."
    )

    return (
        "I couldn't find information about that in the available data."
    )