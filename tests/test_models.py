import pytest

from mi_vecino.answer import ModelError
from mi_vecino.models import connect


def test_claude_names_go_to_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    ask = connect("claude-without-a-price", "instructions", {})

    # Only the Anthropic side refuses a model without a price, before any request leaves
    with pytest.raises(ModelError, match="no price"):
        ask("prompt")
