"""Asks every development question and saves the answers: uv run --env-file .env python -m mi_vecino.runs"""

import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from mi_vecino.answer import SCHEMA, ask_model, build_messages, read_answer
from mi_vecino.corpus import Article, load_corpus
from mi_vecino.embeddings import Vector, embed_articles, embed_question, nearest
from mi_vecino.evaluation import LIMIT, Question, label, load_questions

if TYPE_CHECKING:
    from _typeshed import DataclassInstance  # Exists only for the type checker


@dataclass(frozen=True, slots=True)
class Record:
    question: str
    expected: str
    articles: tuple[str, ...]
    answer: str
    model: str
    seconds: float


def answer_question(
    client: httpx.Client,
    embedding_model: str,
    model: str,
    context_tokens: int,
    question: Question,
    vectors: Sequence[tuple[Article, Vector]],
) -> Record:
    hits = nearest(embed_question(client, embedding_model, question.text), vectors, LIMIT)
    articles = [hit.article for hit in hits]
    start = time.perf_counter()
    answer = read_answer(ask_model(client, model, context_tokens, build_messages(question.text, articles), SCHEMA))
    seconds = round(time.perf_counter() - start, 2)
    return Record(question.text, question.expected, tuple(map(label, articles)), answer, model, seconds)


def append_record(path: Path, record: DataclassInstance) -> None:
    """Add one line, so that a failure halfway keeps the answers already saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def main() -> None:
    questions = load_questions(Path("data/questions.toml"))
    embedding_model = os.environ["EMBEDDING_MODEL"]
    path = Path("results") / f"answers-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120) as client:
        vectors = embed_articles(client, embedding_model, load_corpus(Path("data")).articles_in_force())
        for question in questions:
            record = answer_question(
                client, embedding_model, os.environ["MODEL"], int(os.environ["CONTEXT_TOKENS"]), question, vectors
            )
            append_record(path, record)
            print(f"\n{record.question}  ({record.seconds} s)\n  {record.articles}\n  {record.answer}")
    print(f"\nSaved in {path}")


if __name__ == "__main__":
    main()
