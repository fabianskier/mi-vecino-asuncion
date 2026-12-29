"""Finds the articles that best match a question."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from mi_vecino.corpus import Article


@dataclass(frozen=True, slots=True)
class Hit:
    article: Article
    score: int


def search(question: str, articles: Sequence[Article], limit: int) -> list[Hit]:
    """Return up to `limit` articles, best first, scored by how many different words they share with the question."""
    question_words = _words(question)
    hits = [Hit(article, len(question_words & _words(article.text))) for article in articles]
    matches = [hit for hit in hits if hit.score > 0]
    return sorted(matches, key=lambda hit: hit.score, reverse=True)[:limit]


def _words(text: str) -> set[str]:
    """Split a text into its different words, ignoring case, accents and punctuation."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return set(re.findall(r"\w+", without_accents))
