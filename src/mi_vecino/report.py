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
    first = grade(answer, has_answer=bool(question.expected))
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


@dataclass(frozen=True, slots=True)
class Graded:
    question: Question
    articles: tuple[str, ...]
    answer: str
    model: str
    seconds: float
    final: Final

    @property
    def had_articles(self) -> bool:
        """Whether the search gave the model every article the answer needs."""
        return bool(self.question.expected) and set(self.question.expected) <= set(self.articles)


def grade_run(answers: Path, verdicts: Path, questions: Path) -> list[Graded]:
    known = {question.text: question for question in load_questions(questions)}
    stated: dict[tuple[str, str], dict[str, bool]] = {}
    for verdict in _read(verdicts):
        stated.setdefault((verdict["question"], verdict["answer"]), {})[verdict["fact"]] = verdict["stated"]

    graded: list[Graded] = []
    for record in _read(answers):
        if record["question"] not in known:
            raise ReportError(f"not one of our test questions: {record['question']}")
        question, answer = known[record["question"]], record["answer"]
        final = final_grade(question, answer, stated.get((question.text, answer), {}))
        graded.append(Graded(question, tuple(record["articles"]), answer, record["model"], record["seconds"], final))
    return graded


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: uv run python -m mi_vecino.report results/<answers>.jsonl results/<verdicts>.jsonl")
    run = grade_run(Path(sys.argv[1]), Path(sys.argv[2]), Path("data/questions.toml"))
    for item in run:
        print(f"{item.final.grade:<13} {item.question.text}")
        for reason in item.final.reasons:
            print(f"{'':<13}   {reason}")

    grades = Counter(item.final.grade for item in run)
    wrong_with_articles = sum(item.final.grade is Grade.WRONG and item.had_articles for item in run)
    print()
    for result in Grade:
        print(f"{result:<13} {grades[result]} of {len(run)}")
    print(f"wrong with every right article in hand: {wrong_with_articles} of {grades[Grade.WRONG]}")


if __name__ == "__main__":
    main()
