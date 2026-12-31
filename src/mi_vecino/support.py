"""Finds the parts of an answer that the articles given to the model don't back."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from mi_vecino.answer import ModelError, build_prompt
from mi_vecino.corpus import Article
from mi_vecino.models import Ask

INSTRUCTIONS = """\
You check an answer, in Spanish, against the articles it was written from.
List every part of the answer that states something the articles don't say, copied word for word from the answer.
Another wording is fine when the meaning is the same. Use only the articles, not what you know.
If the articles back the whole answer, leave the list empty.
"""

SCHEMA = {
    "type": "object",
    "properties": {"unsupported": {"type": "array", "items": {"type": "string"}}},
    "required": ["unsupported"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Support:
    unsupported: tuple[str, ...]
    usd: float


def check_support(ask: Ask, question: str, articles: Sequence[Article], answer: str) -> Support:
    reply = ask(f"{build_prompt(question, articles)}\n\nAnswer: {answer}")
    try:
        quotes = json.loads(reply.text)["unsupported"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ModelError(f"the checker gave no readable list: {reply.text}") from error
    if not isinstance(quotes, list) or not all(isinstance(quote, str) for quote in quotes):
        raise ModelError(f"the checker gave no readable list: {reply.text}")
    for quote in quotes:
        if not quote.strip() or quote not in answer:
            raise ModelError(f"the checker quoted something that is not in the answer: {quote!r}")
    return Support(tuple(quotes), reply.usd)
