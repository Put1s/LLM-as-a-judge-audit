"""Wrapper around the Claude API"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import anthropic
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_SYSTEM = "Answer strictly to the point, with no introductory phrases."
DEFAULT_MAX_TOKENS = 1000


class AskError(RuntimeError):
    """A single error type, so calling code does not depend on anthropic.*"""


@dataclass(frozen=True)
class Answer:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    request_id: str | None

    def __str__(self) -> str:
        return self.text


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    """The client is created once: it keeps a connection pool and reuses it."""
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if token:
        auth = {"auth_token": token}  # sent as Authorization: Bearer <...>
    elif api_key:
        auth = {"api_key": api_key}  # sent as x-api-key: <...>
    else:
        raise AskError(
            "Neither ANTHROPIC_AUTH_TOKEN nor ANTHROPIC_API_KEY is set")

    return anthropic.Anthropic(
        base_url=os.environ.get("ANTHROPIC_BASE_URL",
                                "https://api.anthropic.com"),
        timeout=60.0,
        max_retries=3,
        **auth,
    )


def ask_detailed(
    question: str,
    *,
    system: str = DEFAULT_SYSTEM,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float | None = None,
    history: list[dict] | None = None,
) -> Answer:
    """Sends a question and returns the answer along with its metadata."""
    if not question or not question.strip():
        raise ValueError("Empty question")

    params: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [*(history or []), {"role": "user", "content": question}],
    }
    if temperature is not None:
        params["temperature"] = temperature

    try:
        message = get_client().messages.create(**params)
    except anthropic.APIConnectionError as exc:
        raise AskError(f"Server unreachable: {exc}") from exc
    except anthropic.RateLimitError as exc:
        raise AskError(
            "Rate limit exceeded (429), please try again later") from exc
    except anthropic.APIStatusError as exc:
        raise AskError(
            f"API returned {exc.status_code}: {exc.message}") from exc

    text = "".join(b.text for b in message.content if b.type == "text").strip()

    return Answer(
        text=text,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        stop_reason=message.stop_reason,
        request_id=message._request_id,
    )


def ask(question: str, **kwargs) -> str:
    """Short form: question -> string."""
    return ask_detailed(question, **kwargs).text


if __name__ == "__main__":
    answer = ask_detailed("What is a model's context window?")
    print(answer.text)
    if answer.stop_reason == "max_tokens":
        print("[answer truncated by the max_tokens limit]")
    print(
        f"Tokens used: {answer.input_tokens} in / {answer.output_tokens} out"
    )
