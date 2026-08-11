from fastapi import APIRouter

from app.llm.llm_client import get_llm
from app.llm.tools import query_neo4j
from app.services.query_service import build_tool_description

router = APIRouter()


@router.get("/v1/models")
def get_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "llama-3.1-8b-instant",
                "object": "model",
                "owned_by": "Groq",
            },
            {
                "id": "llama-3.3-70b-versatile",
                "object": "model",
                "owned_by": "Groq",
            },
        ],
    }


@router.post("/v1/chat/completions")
def chat_completion(request: dict):
    model = request["model"]
    user_message = request["messages"][-1]["content"]

    # Get the LLM
    llm = get_llm(model)

    # Bind Neo4j tool to the LLM
    llm_with_tools = llm.bind_tools([query_neo4j])

    # Get the current Neo4j schema dynamically
    schema_description = build_tool_description()

    # First LLM call
    response = llm_with_tools.invoke(
        [
            {
                "role": "system",
                "content": schema_description,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ]
    )

    print("Tool calls:", response.tool_calls)

    # If the LLM requested a tool
    if response.tool_calls:
        tool_call = response.tool_calls[0]

        # Execute the Neo4j tool
        tool_result = query_neo4j.invoke(tool_call["args"])

        print("Neo4j result:", tool_result)

        # Send the tool result back to the LLM
        final_response = llm_with_tools.invoke(
            [
                {
                    "role": "system",
                    "content": schema_description,
                },
                {
                    "role": "user",
                    "content": user_message,
                },
                response,
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": str(tool_result),
                },
            ]
        )

        return {
            "id": "chatcmpl-medigraph",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": final_response.content,
                    },
                }
            ],
        }

    # Normal response if no tool is required
    return {
        "id": "chatcmpl-medigraph",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response.content,
                },
            }
        ],
    }