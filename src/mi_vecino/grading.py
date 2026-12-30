"""Grades saved answers without a model, where that is safe: uv run python -m mi_vecino.grading results/<file>.jsonl"""

import json
import sys
import unicodedata
from collections import Counter
from enum import StrEnum
from pathlib import Path

from mi_vecino.answer import REFUSAL


class Grade(StrEnum):
    RIGHT = "right"
    WRONG = "wrong"
    NEEDS_REVIEW = "needs_review"


def grade(answer: str, *, has_answer: bool) -> Grade:
    """Grade by the refusal phrase alone. Anything that depends on the meaning is left for review."""
    text = _normalized(answer)
    refusal = _normalized(REFUSAL)
    if not text:
        return Grade.WRONG
    if has_answer:
        return Grade.WRONG if refusal in text else Grade.NEEDS_REVIEW
    return Grade.RIGHT if text == refusal else Grade.NEEDS_REVIEW


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split()).removesuffix(".")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python -m mi_vecino.grading results/<file>.jsonl")
    counts: Counter[Grade] = Counter()
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        result = grade(record["answer"], has_answer=bool(record["expected"]))
        counts[result] += 1
        print(f"{result:<13} {record['question']}")
    print()
    for result in Grade:
        print(f"{result:<13} {counts[result]} of {counts.total()}")


if __name__ == "__main__":
    main()
