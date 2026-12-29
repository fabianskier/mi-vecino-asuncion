"""Answers a question: uv run --env-file .env python -m mi_vecino "question" """

import os
import sys
from pathlib import Path

import httpx

from mi_vecino.answer import ask_model, build_messages
from mi_vecino.corpus import load_corpus
from mi_vecino.search import search


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: uv run --env-file .env python -m mi_vecino "question"')
    question = sys.argv[1]
    corpus = load_corpus(Path("data"))
    hits = search(question, corpus.articles_in_force(), limit=3)
    if not hits:
        print("No lo pude confirmar.")
        return

    messages = build_messages(question, [hit.article for hit in hits])
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120) as client:
        print(ask_model(client, os.environ["MODEL"], int(os.environ["CONTEXT_TOKENS"]), messages))

    print("\nArticles given to the model:")
    for hit in hits:
        article = hit.article
        status = corpus.statuses[article.ordinance]
        print(f"[{hit.score}] {article.ordinance}, art. {article.number}, page {article.page} ({status})")


if __name__ == "__main__":
    main()
