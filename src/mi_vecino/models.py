"""Picks who answers a prompt from the name of the model: Anthropic or the local server."""

import os
from collections.abc import Callable, Mapping

import anthropic
import httpx

from mi_vecino.answer import ask_model
from mi_vecino.claude import Reply, ask_claude

# Takes the prompt and returns the reply, whichever model is behind
type Ask = Callable[[str], Reply]


def connect(model: str, instructions: str, schema: Mapping[str, object]) -> Ask:
    """Claude models go to Anthropic, which charges for each call. Any other name goes to Ollama."""
    if model.startswith("claude-"):
        claude = anthropic.Anthropic()
        return lambda prompt: ask_claude(claude, model, instructions, prompt, schema)

    ollama = httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120)
    context_tokens = int(os.environ["CONTEXT_TOKENS"])

    def ask_local(prompt: str) -> Reply:
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]
        return Reply(ask_model(ollama, model, context_tokens, messages, schema), 0.0)

    return ask_local
