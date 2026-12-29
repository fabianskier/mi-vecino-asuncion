"""Finds articles by meaning: texts about the same thing get vectors that are close to each other."""

from collections.abc import Sequence

import httpx

from mi_vecino.corpus import Article
from mi_vecino.search import Hit

type Vector = list[float]

# The model was trained with these prefixes, one for questions and another for documents
QUESTION_PREFIX = "task: search result | query: "
ARTICLE_PREFIX = "title: none | text: "
CONTEXT_TOKENS = 2048


class EmbeddingError(RuntimeError):
    """The model server gave no usable vectors."""


def embed_question(client: httpx.Client, model: str, question: str) -> Vector:
    return _embed(client, model, [QUESTION_PREFIX + question])[0]


def embed_articles(client: httpx.Client, model: str, articles: Sequence[Article]) -> list[tuple[Article, Vector]]:
    vectors = _embed(client, model, [ARTICLE_PREFIX + article.text for article in articles])
    return list(zip(articles, vectors, strict=True))


def nearest(question: Vector, articles: Sequence[tuple[Article, Vector]], limit: int) -> list[Hit]:
    """Return the `limit` articles closest to the question. There is always a closest one, even if it doesn't answer."""
    hits = [Hit(article, _similarity(question, vector)) for article, vector in articles]
    return sorted(hits, key=lambda hit: hit.score, reverse=True)[:limit]


def _similarity(a: Vector, b: Vector) -> float:
    """Multiply and add. Ollama returns vectors of length 1, so this is the cosine: 1 means the same direction."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def _embed(client: httpx.Client, model: str, texts: list[str]) -> list[Vector]:
    response = client.post(
        "/api/embed",
        # Fail when a text doesn't fit, instead of silently dropping its end
        json={"model": model, "input": texts, "truncate": False, "options": {"num_ctx": CONTEXT_TOKENS}},
    )
    if response.is_error:
        raise EmbeddingError(f"the model server answered {response.status_code}: {response.text}")
    vectors: list[Vector] = response.json()["embeddings"]
    if len(vectors) != len(texts):
        raise EmbeddingError(f"asked for {len(texts)} vectors, got {len(vectors)}")
    return vectors
