"""Grades a saved run: uv run python -m mi_vecino.report results/<answers>.jsonl results/<verdicts>.jsonl"""

import json
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mi_vecino.evaluation import Question, load_questions
from mi_vecino.grading import Grade, grade


class ReportError(ValueError):
    """The verdicts don't cover the answers."""


@dataclass(frozen=True, slots=True)
class Final:
    grade: Grade
    reasons: tuple[str, ...] = ()


def final_grade(question: Question, answer: str, stated: Mapping[str, bool]) -> Final:
    """Right means that the answer states every required fact and none of the forbidden ones."""
    first = grade(question.expected, answer)
    if first is Grade.RIGHT:
        return Final(first)
    if first is Grade.WRONG:
        return Final(
            first, ("says it couldn't confirm, although an article answers",) if answer.strip() else ("empty answer",)
        )
    if not question.expected:
        return Final(first, ("no article answers, so a person has to read it",))

    unjudged = [fact for fact in (*question.must_say, *question.must_not_say) if fact not in stated]
    if unjudged:
        raise ReportError(f"no verdict on {unjudged} for: {question.text}")
    reasons = [f"doesn't say: {fact}" for fact in question.must_say if not stated[fact]]
    reasons += [f"says: {fact}" for fact in question.must_not_say if stated[fact]]
    return Final(Grade.WRONG if reasons else Grade.RIGHT, tuple(reasons))


def _read(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: uv run python -m mi_vecino.report results/<answers>.jsonl results/<verdicts>.jsonl")
    questions = {question.text: question for question in load_questions(Path("data/questions.toml"))}
    records = _read(sys.argv[1])
    stated: dict[tuple[str, str], dict[str, bool]] = {}
    for verdict in _read(sys.argv[2]):
        stated.setdefault((verdict["question"], verdict["answer"]), {})[verdict["fact"]] = verdict["stated"]

    grades: Counter[Grade] = Counter()
    wrong_with_article = 0
    for record in records:
        question = questions[record["question"]]
        final = final_grade(question, record["answer"], stated.get((question.text, record["answer"]), {}))
        grades[final.grade] += 1
        if final.grade is Grade.WRONG and question.expected in record["articles"]:
            wrong_with_article += 1
        print(f"{final.grade:<13} {question.text}")
        for reason in final.reasons:
            print(f"{'':<13}   {reason}")

    print()
    for result in Grade:
        print(f"{result:<13} {grades[result]} of {len(records)}")
    print(f"wrong with the right article in hand: {wrong_with_article} of {grades[Grade.WRONG]}")


if __name__ == "__main__":
    main()
