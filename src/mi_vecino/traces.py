"""Sends a graded run to Langfuse: uv run --env-file .env python -m mi_vecino.traces results/<answers> results/<verdicts>

Optional, and only for our own test questions: `grade_run` rejects any other text.
"""

import os
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
from langfuse import Langfuse, propagate_attributes
from langfuse.api.core import ApiError

from mi_vecino.report import Graded, grade_run

SETTINGS = ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def send_run(langfuse: Langfuse, name: str, run: Sequence[Graded]) -> None:
    """Send one trace per question, with the search and the answer as separate steps, each with its own score."""
    for number, item in enumerate(run, start=1):
        trace_id = Langfuse.create_trace_id(seed=f"{name}:{number}")
        with (
            propagate_attributes(session_id=name, trace_name="test question"),
            langfuse.start_as_current_observation(
                trace_context={"trace_id": trace_id},
                name="test question",
                as_type="chain",
                input=item.question.text,
                output=item.answer,
                metadata={"expected_articles": list(item.question.expected), "model_seconds": item.seconds},
            ),
        ):
            langfuse.start_observation(
                name="search", as_type="retriever", input=item.question.text, output=list(item.articles)
            ).end()
            langfuse.start_observation(
                name="answer",
                as_type="generation",
                model=item.model,
                input={"question": item.question.text, "articles": list(item.articles)},
                output=item.answer,
            ).end()

        if item.question.expected:
            langfuse.create_score(
                name="right_article_found",
                value=int(item.had_articles),
                data_type="BOOLEAN",
                trace_id=trace_id,
                score_id=f"{trace_id}-search",
            )
        langfuse.create_score(
            name="answer_grade",
            value=item.final.grade.value,
            data_type="CATEGORICAL",
            trace_id=trace_id,
            score_id=f"{trace_id}-answer",
            comment="; ".join(item.final.reasons) or None,
        )


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: uv run --env-file .env python -m mi_vecino.traces results/<answers> results/<verdicts>")
    if missing := [name for name in SETTINGS if not os.environ.get(name)]:
        sys.exit(f"nothing sent: {', '.join(missing)} not set")
    answers = Path(sys.argv[1])
    run = grade_run(answers, Path(sys.argv[2]), Path("data/questions.toml"))

    langfuse = Langfuse()
    try:
        langfuse.auth_check()
    except (httpx.HTTPError, ApiError) as error:  # The server is off, or it rejects the keys
        sys.exit(f"nothing sent: Langfuse didn't accept the connection ({type(error).__name__})")
    send_run(langfuse, answers.stem, run)
    langfuse.flush()
    print(f"Sent {len(run)} traces. Session: {answers.stem}")


if __name__ == "__main__":
    main()
