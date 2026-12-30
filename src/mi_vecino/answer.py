"""Asks a model to answer a question using only the articles that the search found."""

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from mi_vecino.corpus import Article

MAX_ANSWER_TOKENS = 300

REFUSAL = "No lo pude confirmar."

INSTRUCTIONS = f"""\
You help residents of Asunción, Paraguay, understand city ordinances.
Answer in simple Spanish, in at most three sentences.
Use only the articles below. If they don't answer the question, say exactly: "{REFUSAL}"
"""


class ModelError(RuntimeError):
    """The model gave no usable answer."""


def build_messages(question: str, articles: Sequence[Article]) -> list[dict[str, str]]:
    sources = "\n\n".join(f"[Ordenanza {a.ordinance}, artículo {a.number}]\n{a.text}" for a in articles)
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": f"Articles:\n\n{sources}\n\nQuestion: {question}"},
    ]


def ask_model(
    client: httpx.Client,
    model: str,
    context_tokens: int,
    messages: list[dict[str, str]],
    schema: Mapping[str, Any] | None = None,
) -> str:
    """Return the model's text. With a `schema`, the server forces that text to be JSON of that shape."""
    response = client.post(
        "/api/chat",
        json={
            **({"format": schema} if schema else {}),
            "model": model,
            "messages": messages,
            "stream": False,
            # Fail when the prompt doesn't fit, instead of silently dropping part of it
            "truncate": False,
            "shift": False,
            "options": {"num_ctx": context_tokens, "num_predict": MAX_ANSWER_TOKENS, "temperature": 0},
        },
    )
    if response.is_error:
        raise ModelError(f"the model server answered {response.status_code}: {response.text}")
    body = response.json()
    if body["done_reason"] != "stop":
        raise ModelError(f"the answer was cut short: {body['done_reason']}")
    return str(body["message"]["content"]).strip()
