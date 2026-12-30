import json
from typing import Any

import httpx
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mi_vecino.evaluation import Question
from mi_vecino.grading import Grade
from mi_vecino.report import Final, Graded
from mi_vecino.traces import send_run


def sent_by(run: list[Graded]) -> tuple[list[str], list[dict[str, Any]]]:
    """Send a run to a fake server and return the names of the steps and the scores."""
    scores: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        scores.extend(json.loads(request.content))
        return httpx.Response(207, json={"successes": [], "errors": []})

    steps = InMemorySpanExporter()
    langfuse = Langfuse(
        public_key=f"test-{id(steps)}",
        secret_key="test",
        base_url="http://langfuse",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handle)),
        span_exporter=steps,
        tracer_provider=TracerProvider(),
    )
    send_run(langfuse, "run", run)
    langfuse.flush()
    return [span.name for span in steps.get_finished_spans()], scores


def test_search_and_answer_are_separate_steps_with_their_own_scores() -> None:
    question = Question("¿Fiesta?", ("162/2024 art. 13",), ("Needs authorization",))
    final = Final(Grade.WRONG, ("doesn't say: Needs authorization",))

    steps, scores = sent_by([Graded(question, ("162/2024 art. 13",), "No.", "m", 1.5, final)])

    assert sorted(steps) == ["answer", "search", "test question"]
    assert {score["name"]: score["value"] for score in scores} == {"right_article_found": 1, "answer_grade": "wrong"}


def test_question_without_an_article_has_no_search_score() -> None:
    run = [Graded(Question("¿Multa?", ()), (), "No lo pude confirmar.", "m", 1.5, Final(Grade.RIGHT))]

    _, scores = sent_by(run)

    assert [score["name"] for score in scores] == ["answer_grade"]
