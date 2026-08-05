from fastapi import APIRouter, HTTPException, status

from app.auth.jwt import create_access_token
from app.schemas.auth import LoginRequest, TokenResponse
from app.services.auth_service import authenticate_user

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


@router.post(
    "/login",
    response_model=TokenResponse,
)
def login(request: LoginRequest):

    if not authenticate_user(
        request.username,
        request.password,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    access_token = create_access_token(
        data={
            "sub": request.username,
        }
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
    }