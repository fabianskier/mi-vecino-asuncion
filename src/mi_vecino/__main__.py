"""Answers a question: uv run --env-file .env python -m mi_vecino "question" """

import os
import sys
from pathlib import Path

import httpx

from mi_vecino.answer import SCHEMA, ask_model, build_messages, read_answer
from mi_vecino.corpus import load_corpus
from mi_vecino.embeddings import embed_articles, embed_question, nearest


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: uv run --env-file .env python -m mi_vecino "question"')
    question = sys.argv[1]
    corpus = load_corpus(Path("data"))
    embedding_model = os.environ["EMBEDDING_MODEL"]
    with httpx.Client(base_url=os.environ["OLLAMA_URL"], timeout=120) as client:
        articles = embed_articles(client, embedding_model, corpus.articles_in_force())
        hits = nearest(embed_question(client, embedding_model, question), articles, limit=3)
        messages = build_messages(question, [hit.article for hit in hits])
        reply = ask_model(client, os.environ["MODEL"], int(os.environ["CONTEXT_TOKENS"]), messages, SCHEMA)
        print(read_answer(reply))

    print("\nArticles given to the model:")
    for hit in hits:
        article = hit.article
        status = corpus.statuses[article.ordinance]
        print(f"[{hit.score:.2f}] {article.ordinance}, art. {article.number}, page {article.page} ({status})")


if __name__ == "__main__":
    main()
