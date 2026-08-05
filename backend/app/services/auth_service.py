from passlib.context import CryptContext

from app.config.settings import settings

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    return pwd_context.verify(
        plain_password,
        hashed_password,
    )


def authenticate_user(
    username: str,
    password: str,
) -> bool:

    if username != settings.demo_username:
        return False

    return verify_password(
        password,
        settings.demo_password,
    )