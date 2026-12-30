import json
from pathlib import Path

import httpx

from mi_vecino.corpus import Article
from mi_vecino.evaluation import Question
from mi_vecino.runs import Record, answer_question, append_record

HORNS = Article("162/2024", "32", 23, "Queda prohibido el uso de bocinas.")
PARTIES = Article("162/2024", "13", 21, "Deberán solicitar autorización.")


def test_record_keeps_the_articles_the_model_received_in_order() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        return httpx.Response(200, json={"done_reason": "stop", "message": {"content": '{"answer": "No."}'}})

    client = httpx.Client(base_url="http://model", transport=httpx.MockTransport(handle))
    question = Question("¿Puedo tocar bocina?", "162/2024 art. 32")

    record = answer_question(client, "e", "m", 4096, question, [(PARTIES, [0.0, 1.0]), (HORNS, [1.0, 0.0])])

    assert record.articles == ("162/2024 art. 32", "162/2024 art. 13")
    assert (record.question, record.expected, record.answer, record.model) == (
        question.text,
        question.expected,
        "No.",
        "m",
    )


def test_each_record_is_one_readable_line(tmp_path: Path) -> None:
    path = tmp_path / "results" / "answers.jsonl"
    record = Record("¿Árbol?", "", ("162/2024 art. 13",), "Primera línea.\nSegunda.", "m", 1.5)

    append_record(path, record)
    append_record(path, record)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "¿Árbol?" in lines[0]
    assert json.loads(lines[0])["answer"] == record.answer
