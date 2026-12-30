import json

import anthropic
import httpx2
import pytest

from mi_vecino.answer import ModelError
from mi_vecino.claude import ask_claude, cost_usd

SCHEMA = {"type": "object"}


def claude_answering(stop_reason: str, requests: list[httpx2.Request] | None = None) -> anthropic.Anthropic:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "{}"}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }
        return httpx2.Response(200, json=body)

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handle))
    return anthropic.Anthropic(api_key="test", http_client=http_client)


def test_reply_has_the_text_and_the_cost() -> None:
    requests: list[httpx2.Request] = []

    reply = ask_claude(claude_answering("end_turn", requests), "claude-haiku-5-5", "system", "prompt", SCHEMA)

    assert reply.text == "{}"
    assert reply.usd == pytest.approx(0.0002)
    sent = json.loads(requests[0].content)
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_unfinished_reply_is_an_error(stop_reason: str) -> None:
    with pytest.raises(ModelError, match=stop_reason):
        ask_claude(claude_answering(stop_reason), "claude-haiku-5-5", "system", "prompt", SCHEMA)


def test_model_without_a_price_is_never_called() -> None:
    requests: list[httpx2.Request] = []

    with pytest.raises(ModelError, match="no price"):
        ask_claude(claude_answering("end_turn", requests), "claude-other", "system", "prompt", SCHEMA)

    assert requests == []


def test_prompt_above_the_priced_size_is_an_error() -> None:
    with pytest.raises(ModelError, match="another price"):
        cost_usd("claude-haiku-5-5", 100_001, 1)
