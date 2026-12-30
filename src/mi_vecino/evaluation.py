"""Measures the search against questions with a known answer: uv run --env-file .env python -m mi_vecino.evaluation"""

import os
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

from mi_vecino.corpus import Article, Status, load_corpus
from mi_vecino.embeddings import Vector, embed_articles, embed_question, nearest
from mi_vecino.search import Hit, search

LIMIT = 3


class QuestionError(ValueError):
    """A test question is written in a way that would give a false grade."""


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    expected: tuple[str, ...]  # Every article the answer needs, or none when no loaded article answers
    must_say: tuple[str, ...] = ()
    must_not_say: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Outcome:
    question: Question
    found: tuple[str, ...]
    repealed_first: bool

    @property
    def rank(self) -> int | None:
        """How many articles to read, from the top, to have every expected one. None when any is missing."""
        if not set(self.question.expected) <= set(self.found):
            return None
        return max(self.found.index(name) for name in self.question.expected) + 1

    @property
    def right_first(self) -> bool:
        return bool(self.found) and self.found[0] in self.question.expected


def load_questions(path: Path) -> list[Question]:
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["questions"]
    for row in rows:
        if not isinstance(row["expected"], list):  # tuple("162/2024") would split the name into letters
            raise QuestionError(f"expected must be a list in: {row['text']}")
    return [
        Question(
            row["text"], tuple(row["expected"]), tuple(row.get("must_say", ())), tuple(row.get("must_not_say", ()))
        )
        for row in rows
    ]


def evaluate_search(
    questions: Sequence[Question], find: Callable[[str], Sequence[Hit]], statuses: dict[str, Status]
) -> list[Outcome]:
    """Search every question that has an answer. The ones without it are for judging the model, not the search."""
    outcomes: list[Outcome] = []
    for question in questions:
        if not question.expected:
            continue
        found = [hit.article for hit in find(question.text)]
        repealed_first = bool(found) and statuses[found[0].ordinance] is Status.REPEALED
        outcomes.append(Outcome(question, tuple(map(label, found)), repealed_first))
    return outcomes


def label(article: Article) -> str:
    return f"{article.ordinance} art. {article.number}"


def main() -> None:
    corpus = load_corpus(Path("data"))
    questions = load_questions(Path("data/questions.toml"))
    model = os.environ["EMBEDDING_MODEL"]
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120) as client:
        for name, articles in (("ignoring the status", corpus.articles), ("in force only", corpus.articles_in_force())):
            vectors = embed_articles(client, model, articles)

            def by_words(text: str, articles: Sequence[Article] = articles) -> list[Hit]:
                return search(text, articles, LIMIT)

            def by_meaning(text: str, vectors: Sequence[tuple[Article, Vector]] = vectors) -> list[Hit]:
                return nearest(embed_question(client, model, text), vectors, LIMIT)

            _report(f"words, {name}", evaluate_search(questions, by_words, corpus.statuses))
            _report(f"meaning, {name}", evaluate_search(questions, by_meaning, corpus.statuses))


def _report(name: str, outcomes: Sequence[Outcome]) -> None:
    total = len(outcomes)
    print(f"\n== {name}")
    for outcome in outcomes:
        if not outcome.right_first or outcome.rank is None:
            print(f"  rank {outcome.rank or '-'}  {outcome.question.text}")
    print(f"  a right article first:           {sum(outcome.right_first for outcome in outcomes)} of {total}")
    print(
        f"  every right article in the top {LIMIT}: {sum(outcome.rank is not None for outcome in outcomes)} of {total}"
    )
    print(f"  repealed article first:          {sum(outcome.repealed_first for outcome in outcomes)} of {total}")


if __name__ == "__main__":
    main()
