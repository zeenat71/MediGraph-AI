from langchain_groq import ChatGroq

from app.config.settings import settings


def get_llm(model: str) -> ChatGroq:
    return ChatGroq(
        model=model,
        groq_api_key=settings.groq_api_key,
        temperature=0,
    )