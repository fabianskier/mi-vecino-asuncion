"""Asks a Claude model through the Anthropic API and works out what the call cost."""

from collections.abc import Mapping
from dataclasses import dataclass

import anthropic

from mi_vecino.answer import ModelError

MAX_TOKENS = 2048  # Thinking and reply together

# US dollars per million tokens, input and output, for prompts up to PRICED_PROMPT_TOKENS.
# Checked on 2026-12-29: https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
PRICED_PROMPT_TOKENS = 100_000


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    usd: float


def ask_claude(
    client: anthropic.Anthropic, model: str, system: str, prompt: str, schema: Mapping[str, object]
) -> Reply:
    """Return JSON of the shape of `schema`, with its cost."""
    if model not in PRICES:
        raise ModelError(f"no price for {model}: add it to PRICES before using it")
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": dict(schema)}},
    )
    if response.stop_reason != "end_turn":
        raise ModelError(f"{model} gave no usable reply: {response.stop_reason}")
    text = "".join(block.text for block in response.content if block.type == "text")
    return Reply(text, cost_usd(model, response.usage.input_tokens, response.usage.output_tokens))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if input_tokens > PRICED_PROMPT_TOKENS:
        raise ModelError(f"a prompt of {input_tokens} tokens has another price")
    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
