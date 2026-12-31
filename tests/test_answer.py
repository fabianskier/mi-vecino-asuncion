import json

import httpx
import pytest

from mi_vecino.answer import REFUSAL, ModelError, ask_model, build_prompt, read_answer
from mi_vecino.corpus import Article, Status


def client_answering(status: int, body: dict[str, object], requests: list[httpx.Request] | None = None) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(status, json=body)

    return httpx.Client(base_url="http://model", transport=httpx.MockTransport(handle))


def test_prompt_carries_the_question_and_each_article_with_its_source() -> None:
    article = Article("162/2024", "32", 23, "Queda prohibido el uso de bocinas.")

    prompt = build_prompt("¿Puedo tocar bocina?", [article])

    assert "[Ordenanza 162/2024, artículo 32]\nQueda prohibido el uso de bocinas." in prompt
    assert "¿Puedo tocar bocina?" in prompt


def test_answer_text_is_returned() -> None:
    client = client_answering(200, {"done_reason": "stop", "message": {"content": " No. "}})

    assert ask_model(client, "m", 4096, []) == "No."


def test_context_size_is_explicit_and_truncation_is_off() -> None:
    requests: list[httpx.Request] = []
    client = client_answering(200, {"done_reason": "stop", "message": {"content": "No."}}, requests)

    ask_model(client, "m", 4096, [])

    sent = json.loads(requests[0].content)
    assert (sent["options"]["num_ctx"], sent["truncate"], sent["shift"]) == (4096, False, False)


def test_schema_is_sent_as_the_format() -> None:
    requests: list[httpx.Request] = []
    client = client_answering(200, {"done_reason": "stop", "message": {"content": "{}"}}, requests)

    ask_model(client, "m", 4096, [], {"type": "object"})

    assert json.loads(requests[0].content)["format"] == {"type": "object"}


def test_rejected_prompt_is_an_error() -> None:
    client = client_answering(400, {"error": "prompt too long"})

    with pytest.raises(ModelError, match=r"400.*prompt too long"):
        ask_model(client, "m", 4096, [])


def test_answer_cut_short_is_an_error() -> None:
    client = client_answering(200, {"done_reason": "length", "message": {"content": "No está"}})

    with pytest.raises(ModelError, match="cut short"):
        ask_model(client, "m", 4096, [])


def test_answer_is_read_from_its_field() -> None:
    assert read_answer('{"answer": " Está prohibido. "}') == "Está prohibido."


@pytest.mark.parametrize("answer", ["", "  "])
def test_empty_answer_becomes_the_refusal(answer: str) -> None:
    assert read_answer(json.dumps({"answer": answer})) == REFUSAL


@pytest.mark.parametrize("reply", ["No.", "[]", "{}", '{"answer": null}'])
def test_reply_without_an_answer_field_is_an_error(reply: str) -> None:
    with pytest.raises(ModelError, match="no readable answer"):
        read_answer(reply)


def test_prompt_says_which_articles_are_repealed_only_when_asked() -> None:
    old, new = Article("1/2020", "8", 3, "No hace falta permiso."), Article("2/2024", "13", 21, "Hace falta permiso.")
    statuses = {"1/2020": Status.REPEALED, "2/2024": Status.IN_FORCE}

    told = build_prompt("¿Fiesta?", [old, new], statuses)

    assert "[Ordenanza 1/2020, artículo 8, derogada]" in told
    assert "[Ordenanza 2/2024, artículo 13, vigente]" in told
    assert "derogada" not in build_prompt("¿Fiesta?", [old, new])
