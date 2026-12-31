"""Asks a model whether a saved answer states each fact: uv run --env-file .env python -m mi_vecino.judge results/<file>"""

import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from mi_vecino.answer import ModelError
from mi_vecino.evaluation import load_questions
from mi_vecino.grading import Grade, grade
from mi_vecino.models import Ask, connect
from mi_vecino.runs import append_record

INSTRUCTIONS = """\
You check whether an answer states a fact. The answer is in Spanish and the fact is in English.
The answer states the fact if a reader would learn it from the answer, in any wording.
Judge only what the answer says, not whether it is true. If a part of the fact is missing, the answer doesn't state it.
"""

SCHEMA = {
    "type": "object",
    "properties": {"states_fact": {"type": "boolean"}},
    "required": ["states_fact"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Verdict:
    question: str
    answer: str
    kind: str
    fact: str
    stated: bool
    judge: str
    usd: float


def judge_fact(ask: Ask, judge: str, *, question: str, answer: str, kind: str, fact: str) -> Verdict:
    reply = ask(f"Question: {question}\n\nAnswer: {answer}\n\nFact: {fact}")
    try:
        stated = json.loads(reply.text)["states_fact"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ModelError(f"the judge gave no verdict: {reply.text}") from error
    if not isinstance(stated, bool):
        raise ModelError(f"the judge gave no verdict: {reply.text}")
    return Verdict(question, answer, kind, fact, stated, judge, reply.usd)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: uv run --env-file .env python -m mi_vecino.judge results/<file>.jsonl")
    questions = {question.text: question for question in load_questions(Path("data/questions.toml"))}
    judge = os.environ["JUDGE_MODEL"]
    ask = connect(judge, INSTRUCTIONS, SCHEMA)
    path = Path("results") / f"verdicts-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl"
    total_usd = 0.0
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if grade(record["answer"], has_answer=bool(record["expected"])) is not Grade.NEEDS_REVIEW:
            continue
        text, answer = record["question"], record["answer"]
        print(f"\n{text}\n  {answer}")
        for kind, facts in (("must", questions[text].must_say), ("must not", questions[text].must_not_say)):
            for fact in facts:
                verdict = judge_fact(ask, judge, question=text, answer=answer, kind=kind, fact=fact)
                append_record(path, verdict)
                total_usd += verdict.usd
                print(f"  {kind:<8}  {'yes' if verdict.stated else 'no':<3}  {fact}")
    print(f"\nJudge: {judge}. Cost: US$ {total_usd:.6f}. Saved in {path}")


if __name__ == "__main__":
    main()
