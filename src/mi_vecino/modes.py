"""Three ways to deal with repealed ordinances, to compare them on the same questions."""

from collections.abc import Mapping
from enum import StrEnum

from mi_vecino.answer import INSTRUCTIONS
from mi_vecino.corpus import Article, Corpus, Status

TOLD_INSTRUCTIONS = f"{INSTRUCTIONS}Each article says whether it is in force. Answer only with the articles in force.\n"


class Mode(StrEnum):
    IGNORE = "ignore"  # Search everything and say nothing about the status, like an ordinary RAG
    TELL = "tell"  # Search everything and let the model discard what is repealed
    FILTER = "filter"  # The code never gives a repealed article to the model


def searchable(corpus: Corpus, mode: Mode) -> tuple[Article, ...]:
    return corpus.articles_in_force() if mode is Mode.FILTER else corpus.articles


def shown_statuses(corpus: Corpus, mode: Mode) -> Mapping[str, Status] | None:
    return corpus.statuses if mode is Mode.TELL else None


def instructions(mode: Mode) -> str:
    return TOLD_INSTRUCTIONS if mode is Mode.TELL else INSTRUCTIONS
