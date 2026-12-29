"""Finds the articles that best match a question."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import snowballstemmer  # type: ignore[import-untyped]  # the package ships no types

from mi_vecino.corpus import Article

# Words that appear in almost any text and say nothing about its topic, without accents
_COMMON = """
a al ante con de del desde e el ella ellas ellos en entre es esta este estas estos ha hasta la las le les lo los
me mi mis no o para por que se si sin sobre son su sus tu tus u un una unas unos y ya
"""
COMMON_WORDS = frozenset(_COMMON.split())


@dataclass(frozen=True, slots=True)
class Hit:
    article: Article
    score: float


def search(question: str, articles: Sequence[Article], limit: int) -> list[Hit]:
    """Return up to `limit` articles, best first, scored by how many different stems they share with the question."""
    question_words = _words(question)
    hits = [Hit(article, len(question_words & _words(article.text))) for article in articles]
    matches = [hit for hit in hits if hit.score > 0]
    return sorted(matches, key=lambda hit: hit.score, reverse=True)[:limit]


def _words(text: str) -> set[str]:
    """Reduce a text to the stems of its meaningful words: "Bocinas" and "bocina" give the same one."""
    stemmer = snowballstemmer.stemmer("spanish")
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text.casefold()))
    return {_without_accents(stemmer.stemWord(word)) for word in words if _without_accents(word) not in COMMON_WORDS}


def _without_accents(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(char for char in decomposed if not unicodedata.combining(char))
