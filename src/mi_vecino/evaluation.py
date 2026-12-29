"""Measures the search against questions with a known answer: uv run python -m mi_vecino.evaluation"""

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mi_vecino.corpus import Article, Status, load_corpus
from mi_vecino.search import search

LIMIT = 3


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    expected: str


@dataclass(frozen=True, slots=True)
class Outcome:
    question: Question
    found: tuple[str, ...]
    repealed_first: bool

    @property
    def rank(self) -> int | None:
        """Position of the right article, starting at 1, or None when it wasn't found."""
        return self.found.index(self.question.expected) + 1 if self.question.expected in self.found else None


def load_questions(path: Path) -> list[Question]:
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["questions"]
    return [Question(row["text"], row["expected"]) for row in rows]


def evaluate_search(
    questions: Sequence[Question], articles: Sequence[Article], statuses: dict[str, Status]
) -> list[Outcome]:
    """Search every question that has an answer. The ones without it are for judging the model, not the search."""
    outcomes: list[Outcome] = []
    for question in questions:
        if not question.expected:
            continue
        found = [hit.article for hit in search(question.text, articles, LIMIT)]
        repealed_first = bool(found) and statuses[found[0].ordinance] is Status.REPEALED
        outcomes.append(Outcome(question, tuple(map(_label, found)), repealed_first))
    return outcomes


def _label(article: Article) -> str:
    return f"{article.ordinance} art. {article.number}"


def main() -> None:
    corpus = load_corpus(Path("data"))
    questions = load_questions(Path("data/questions.toml"))
    for name, articles in (("ignoring the status", corpus.articles), ("in force only", corpus.articles_in_force())):
        outcomes = evaluate_search(questions, articles, corpus.statuses)
        total = len(outcomes)
        print(f"\n== {name}")
        for outcome in outcomes:
            print(f"  rank {outcome.rank or '-'}  {outcome.question.text}")
        print(f"  right article first:       {sum(outcome.rank == 1 for outcome in outcomes)} of {total}")
        print(f"  right article in the top {LIMIT}: {sum(outcome.rank is not None for outcome in outcomes)} of {total}")
        print(f"  repealed article first:    {sum(outcome.repealed_first for outcome in outcomes)} of {total}")


if __name__ == "__main__":
    main()
