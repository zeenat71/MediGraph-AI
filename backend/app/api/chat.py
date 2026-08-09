from fastapi import APIRouter

from app.llm.llm_client import llm

router = APIRouter()


@router.get("/v1/models")
def get_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "llama-3.1-8b-instant",
                "object": "model",
                "owned_by":"Groq",
            }
        ],
    }


@router.post("/v1/chat/completions")
def chat_completion(request: dict):
    user_message = request["messages"][-1]["content"]

    response = llm.invoke(user_message)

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