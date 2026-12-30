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

from mi_vecino.answer import INSTRUCTIONS, SCHEMA, build_prompt, read_answer
from mi_vecino.corpus import Article, load_corpus
from mi_vecino.embeddings import Vector, embed_articles, embed_question, nearest
from mi_vecino.evaluation import LIMIT, Question, label, load_questions
from mi_vecino.models import Ask, connect

if TYPE_CHECKING:
    from _typeshed import DataclassInstance  # Exists only for the type checker


@dataclass(frozen=True, slots=True)
class Record:
    question: str
    expected: tuple[str, ...]
    articles: tuple[str, ...]
    answer: str
    model: str
    seconds: float
    usd: float


def answer_question(
    client: httpx.Client,
    embedding_model: str,
    ask: Ask,
    model: str,
    question: Question,
    vectors: Sequence[tuple[Article, Vector]],
) -> Record:
    hits = nearest(embed_question(client, embedding_model, question.text), vectors, LIMIT)
    articles = [hit.article for hit in hits]
    start = time.perf_counter()
    reply = ask(build_prompt(question.text, articles))
    seconds = round(time.perf_counter() - start, 2)
    found = tuple(map(label, articles))
    return Record(question.text, question.expected, found, read_answer(reply.text), model, seconds, reply.usd)


def append_record(path: Path, record: DataclassInstance) -> None:
    """Add one line, so that a failure halfway keeps the answers already saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def main() -> None:
    questions = load_questions(Path("data/questions.toml"))
    embedding_model = os.environ["EMBEDDING_MODEL"]
    model = os.environ["MODEL"]
    ask = connect(model, INSTRUCTIONS, SCHEMA)
    total_usd = 0.0
    path = Path("results") / f"answers-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120) as client:
        vectors = embed_articles(client, embedding_model, load_corpus(Path("data")).articles_in_force())
        for question in questions:
            record = answer_question(client, embedding_model, ask, model, question, vectors)
            append_record(path, record)
            total_usd += record.usd
            print(f"\n{record.question}  ({record.seconds} s)\n  {record.articles}\n  {record.answer}")
    print(f"\nModel: {model}. Cost: US$ {total_usd:.6f}. Saved in {path}")


if __name__ == "__main__":
    main()
