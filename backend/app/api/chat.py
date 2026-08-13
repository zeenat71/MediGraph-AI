from fastapi import APIRouter

from app.llm.agent import run_agent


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
    messages = request["messages"]

    final_response = run_agent(
        model=model,
        messages_history=messages,
    )

    return {
        "id": "chatcmpl-medigraph",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_response,
                },
            }
        ],
    }