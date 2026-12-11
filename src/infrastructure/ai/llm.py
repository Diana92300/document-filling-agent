import os
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from openai import APIConnectionError
from pydantic import ValidationError

from src.config import OPENAI_REASONING_EFFORT, Settings

TEMPORARY_STATUS_CODES = (408, 429, 500, 502, 503, 504)


class OpenAIChat(ChatOpenAI):
    def bind_tools(self, tools, **kwargs):
        kwargs.setdefault("strict", False)
        return super().bind_tools(tools, **kwargs)

    def with_structured_output(self, schema=None, **kwargs):
        kwargs.setdefault("method", "function_calling")
        kwargs.setdefault("strict", False)
        return super().with_structured_output(schema, **kwargs)


def create_chat_model(settings: Settings) -> BaseChatModel:
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is missing: add it to the .env file")
    return OpenAIChat(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        use_responses_api=True,
        reasoning_effort=OPENAI_REASONING_EFFORT,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=settings.llm_requests_per_minute / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,
        ),
    )


def api_error(error: Exception) -> tuple[str, bool]:
    if isinstance(error, APIConnectionError):
        return "OpenAI connection error", True

    if isinstance(error, ValidationError):
        return "Invalid structured output", False

    status = getattr(error, "status_code", None)

    if status is not None:
        code = getattr(error, "code", None)
        temporary = status in TEMPORARY_STATUS_CODES and code != "insufficient_quota"
        return f"HTTP {status}", temporary

    return type(error).__name__, False


def call_with_retry(call, max_attempts):
    for attempt in range(max_attempts):
        try:
            return call()
        except Exception as error:
            message, temporary = api_error(error)
            retry = temporary and attempt + 1 < max_attempts
            delay = min(2**attempt, 16)
            print(f"[llm] {message}" + (f", retry in {delay}s" if retry else ""), flush=True)
            if not retry:
                raise
            time.sleep(delay)
