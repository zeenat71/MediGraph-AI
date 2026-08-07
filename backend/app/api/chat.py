from fastapi import APIRouter

router = APIRouter()


@router.get("/v1/models")
def get_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "medigraph-ai",
                "object": "model",
                "owned_by": "MediGraph-AI"
            }
        ]
    }


@router.post("/v1/chat/completions")
def chat_completion(request: dict):
    user_message = request["messages"][-1]["content"]

    return {
        "id": "chatcmpl-medigraph",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"You asked: {user_message}"
                }
            }
        ]
    }