from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_current_user
from app.schemas.cypher import CypherQueryRequest
from app.services.query_service import execute_cypher_query

router = APIRouter()


@router.post("/cypher")
def execute_cypher(
    request: CypherQueryRequest,
    current_user: dict = Depends(get_current_user),
):
    try:
        result = execute_cypher_query(request.query)

        return {
            "data": result,
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )