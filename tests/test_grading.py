import pytest

from mi_vecino.grading import Grade, grade


@pytest.mark.parametrize(
    ("has_answer", "answer", "result"),
    [
        pytest.param(False, "No lo pude confirmar.", Grade.RIGHT, id="admits there is no answer"),
        pytest.param(False, " no lo  pude confirmar\n", Grade.RIGHT, id="case, spaces and period don't matter"),
        pytest.param(False, "La multa es de 10 jornales.", Grade.NEEDS_REVIEW, id="answers without an article"),
        pytest.param(
            False, "No lo pude confirmar. La multa es alta.", Grade.NEEDS_REVIEW, id="admits it and adds more"
        ),
        pytest.param(True, "No lo pude confirmar.", Grade.WRONG, id="gives up with an answer in hand"),
        pytest.param(True, "No lo pude confirmar. Está prohibido.", Grade.WRONG, id="contradicts itself"),
        pytest.param(True, "Están prohibidas.", Grade.NEEDS_REVIEW, id="meaning has to be read"),
        pytest.param(True, "", Grade.WRONG, id="empty answer"),
    ],
)
def test_only_safe_cases_are_graded(has_answer: bool, answer: str, result: Grade) -> None:
    assert grade(answer, has_answer=has_answer) is result
