"""Asks a model to answer a question using only the articles that the search found."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from mi_vecino.corpus import Article, Status

MAX_ANSWER_TOKENS = 300

REFUSAL = "No lo pude confirmar."

STATUS_NAMES = {
    Status.IN_FORCE: "vigente",
    Status.REPEALED: "derogada",
    Status.PARTIALLY_REPEALED: "derogada en parte",
    Status.UNKNOWN: "vigencia sin confirmar",
}

INSTRUCTIONS = """\
You help residents of Asunción, Paraguay, understand city ordinances.
Use only the articles below. Don't add advice or offices that they don't mention.
Reply in JSON with one field:
- "answer": the answer in simple Spanish, in at most three sentences. If the articles don't answer the question, leave it empty.
"""

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


class ModelError(RuntimeError):
    """The model gave no usable answer."""


def build_prompt(question: str, articles: Sequence[Article], statuses: Mapping[str, Status] | None = None) -> str:
    """Join the articles and the question. With `statuses`, each article also says whether it is in force."""

    def heading(article: Article) -> str:
        status = f", {STATUS_NAMES[statuses[article.ordinance]]}" if statuses else ""
        return f"[Ordenanza {article.ordinance}, artículo {article.number}{status}]"

    sources = "\n\n".join(f"{heading(article)}\n{article.text}" for article in articles)
    return f"Articles:\n\n{sources}\n\nQuestion: {question}"


def read_answer(reply: str) -> str:
    """Return the model's answer, or the refusal when it left the answer empty. Only the code writes the refusal."""
    try:
        answer = json.loads(reply)["answer"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ModelError(f"the model gave no readable answer: {reply}") from error
    if not isinstance(answer, str):
        raise ModelError(f"the model gave no readable answer: {reply}")
    return answer.strip() or REFUSAL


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
