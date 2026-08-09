from langchain_groq import ChatGroq

from app.config.settings import settings


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=settings.groq_api_key,
    temperature=0,
)