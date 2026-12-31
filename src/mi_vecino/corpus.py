"""Loads the reviewed ordinances and articles from the data files."""

import tomllib
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any


class CorpusError(ValueError):
    """The data files contradict themselves."""


class Status(StrEnum):
    IN_FORCE = "in_force"
    REPEALED = "repealed"
    PARTIALLY_REPEALED = "partially_repealed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Article:
    ordinance: str
    number: str
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class Corpus:
    articles: tuple[Article, ...]
    statuses: dict[str, Status]

    def articles_in_force(self) -> tuple[Article, ...]:
        """Leave out every article whose ordinance is not confirmed as in force."""
        return tuple(article for article in self.articles if self.statuses[article.ordinance] is Status.IN_FORCE)


def load_corpus(data_dir: Path) -> Corpus:
    register = tomllib.loads((data_dir / "ordinances.toml").read_text(encoding="utf-8"))
    declared: dict[str, Status] = {}
    statuses: dict[str, Status] = {}
    for row in register["ordinances"]:
        if row["id"] in declared:
            raise CorpusError(f"{row['id']} is listed twice")
        declared[row["id"]] = Status(row["status"])
        statuses[row["id"]] = _confirmed_status(row)

    _check_relations(register.get("relations", []), declared)

    articles: list[Article] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted((data_dir / "articles").glob("*.toml")):
        document = tomllib.loads(path.read_text(encoding="utf-8"))
        ordinance = document["ordinance"]
        if ordinance not in declared:
            raise CorpusError(f"{path.name}: {ordinance} is not in ordinances.toml")
        for row in document["articles"]:
            if (ordinance, row["number"]) in seen:
                raise CorpusError(f"{ordinance} has article {row['number']} twice")
            seen.add((ordinance, row["number"]))
            if not isinstance(row.get("reviewed_on"), date):
                continue  # Nobody has compared its text with the PDF yet
            articles.append(Article(ordinance, row["number"], row["page"], row["text"].strip()))
    return Corpus(tuple(articles), statuses)


def _confirmed_status(row: dict[str, Any]) -> Status:
    """A status that no person has reviewed counts as unknown."""
    return Status(row["status"]) if isinstance(row.get("reviewed_on"), date) else Status.UNKNOWN


def _check_relations(relations: list[dict[str, Any]], declared: dict[str, Status]) -> None:
    for relation in relations:
        for end in (relation["source"], relation["target"]):
            if end not in declared:
                raise CorpusError(f"a relation names {end}, which is not listed")
        if not relation["evidence"].strip():
            raise CorpusError(f"{relation['source']} {relation['action']} {relation['target']} has no evidence")
        if relation["action"] == "repeals" and declared[relation["target"]] is Status.IN_FORCE:
            raise CorpusError(f"{relation['target']} is in force, but {relation['source']} repeals it")
