import json

import httpx
import pytest

from mi_vecino.corpus import Article
from mi_vecino.embeddings import EmbeddingError, embed_articles, embed_question, nearest
from mi_vecino.search import Hit

HORNS = Article("1/2020", "1", 1, "bocinas")
PARTIES = Article("1/2020", "2", 1, "fiestas")


def client_answering(status: int, body: dict[str, object], requests: list[httpx.Request] | None = None) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(status, json=body)

    return httpx.Client(base_url="http://model", transport=httpx.MockTransport(handle))


def test_closest_article_comes_first() -> None:
    articles = [(HORNS, [0.0, 1.0]), (PARTIES, [1.0, 0.0])]

    assert nearest([1.0, 0.0], articles, limit=2) == [Hit(PARTIES, 1.0), Hit(HORNS, 0.0)]


def test_limit_keeps_only_the_closest() -> None:
    articles = [(HORNS, [0.0, 1.0]), (PARTIES, [1.0, 0.0])]

    assert nearest([1.0, 0.0], articles, limit=1) == [Hit(PARTIES, 1.0)]


def test_each_article_keeps_its_own_vector() -> None:
    client = client_answering(200, {"embeddings": [[0.0, 1.0], [1.0, 0.0]]})

    assert embed_articles(client, "m", [HORNS, PARTIES]) == [(HORNS, [0.0, 1.0]), (PARTIES, [1.0, 0.0])]


def test_question_prefix_and_no_truncation_are_sent() -> None:
    requests: list[httpx.Request] = []
    client = client_answering(200, {"embeddings": [[1.0]]}, requests)

    embed_question(client, "m", "¿bocina?")

    sent = json.loads(requests[0].content)
    assert (sent["input"], sent["truncate"]) == (["task: search result | query: ¿bocina?"], False)


def test_text_that_does_not_fit_is_an_error() -> None:
    client = client_answering(400, {"error": "input too long"})

    with pytest.raises(EmbeddingError, match="input too long"):
        embed_question(client, "m", "¿bocina?")


def test_missing_vector_is_an_error() -> None:
    client = client_answering(200, {"embeddings": [[1.0]]})

    with pytest.raises(EmbeddingError, match="asked for 2 vectors, got 1"):
        embed_articles(client, "m", [HORNS, PARTIES])
