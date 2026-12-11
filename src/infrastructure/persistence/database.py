from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from src.config import Settings
from src.domain.exceptions import DatabaseError

CONNECT_TIMEOUT_SECONDS = 5


def describe_error(error: psycopg.Error) -> str:
    lines = str(error).strip().splitlines()
    message = lines[0] if lines else ""
    return f"{type(error).__name__}: {message}".strip()


@contextmanager
def connect(settings: Settings) -> Iterator[psycopg.Connection]:
    missing = []
    if not settings.postgres_user:
        missing.append("POSTGRES_USER")
    if settings.postgres_password is None or not settings.postgres_password.get_secret_value():
        missing.append("POSTGRES_PASSWORD")
    if not settings.postgres_db:
        missing.append("POSTGRES_DB")
    if missing:
        raise DatabaseError(f"Missing database settings in .env: {', '.join(missing)}")

    address = f"{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    try:
        connection = psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password.get_secret_value(),
            connect_timeout=CONNECT_TIMEOUT_SECONDS,
        )
    except psycopg.Error as error:
        raise DatabaseError(
            f"Cannot connect to PostgreSQL at {address}: {describe_error(error)}"
        ) from error

    try:
        with connection:
            yield connection
    except psycopg.Error as error:
        raise DatabaseError(f"Database error at {address}: {describe_error(error)}") from error
