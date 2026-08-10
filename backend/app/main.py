from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.api.chat import router as chat_router
from app.api.auth_routes import router as auth_router
from app.database.neo4j import close, connect, get_driver


@asynccontextmanager
async def lifespan(app: FastAPI):
    connect()

    yield

    close()


app = FastAPI(
    lifespan=lifespan,
)

app.include_router(chat_router)
app.include_router(router)
app.include_router(auth_router)


@app.get("/health")
def health_check():
    driver = get_driver()

    if driver is None:
        return {
            "status": "error",
            "neo4j": "not connected",
        }

    try:
        driver.verify_connectivity()

        return {
            "status": "ok",
            "neo4j": "connected",
        }

    except Exception as e:
        return {
            "status": "error",
            "neo4j": "disconnected",
            "details": str(e),
        }