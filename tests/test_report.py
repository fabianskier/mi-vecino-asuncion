import pytest

from mi_vecino.evaluation import Question
from mi_vecino.grading import Grade
from mi_vecino.report import Final, ReportError, final_grade

PARTY = Question("¿Fiesta?", "162/2024 art. 13", ("Needs authorization",), ("Banned",))
FINE = Question("¿Multa?", "")


@pytest.mark.parametrize(
    ("needs_authorization", "banned", "expected"),
    [
        (True, False, Final(Grade.RIGHT)),
        (False, False, Final(Grade.WRONG, ("doesn't say: Needs authorization",))),
        (True, True, Final(Grade.WRONG, ("says: Banned",))),
        (False, True, Final(Grade.WRONG, ("doesn't say: Needs authorization", "says: Banned"))),
    ],
)
def test_right_needs_every_required_fact_and_no_forbidden_one(
    needs_authorization: bool, banned: bool, expected: Final
) -> None:
    stated = {"Needs authorization": needs_authorization, "Banned": banned}

    assert final_grade(PARTY, "Una respuesta.", stated) == expected


def test_giving_up_is_wrong_without_asking_the_judge() -> None:
    assert final_grade(PARTY, "No lo pude confirmar.", {}).grade is Grade.WRONG


def test_admitting_there_is_no_answer_is_right() -> None:
    assert final_grade(FINE, "No lo pude confirmar.", {}) == Final(Grade.RIGHT)


def test_answer_without_an_article_is_left_for_a_person() -> None:
    assert final_grade(FINE, "La multa es alta.", {}).grade is Grade.NEEDS_REVIEW


def test_missing_verdict_is_an_error() -> None:
    with pytest.raises(ReportError, match="Banned"):
        final_grade(PARTY, "Una respuesta.", {"Needs authorization": True})
