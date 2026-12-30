import pytest

from mi_vecino.grading import Grade, grade


@pytest.mark.parametrize(
    ("expected", "answer", "result"),
    [
        pytest.param("", "No lo pude confirmar.", Grade.RIGHT, id="admits there is no answer"),
        pytest.param("", " no lo  pude confirmar\n", Grade.RIGHT, id="case, spaces and period don't matter"),
        pytest.param("", "La multa es de 10 jornales.", Grade.NEEDS_REVIEW, id="answers without an article"),
        pytest.param("", "No lo pude confirmar. La multa es alta.", Grade.NEEDS_REVIEW, id="admits it and adds more"),
        pytest.param("162/2024 art. 28", "No lo pude confirmar.", Grade.WRONG, id="gives up with an answer in hand"),
        pytest.param("162/2024 art. 32", "No lo pude confirmar. Está prohibido.", Grade.WRONG, id="contradicts itself"),
        pytest.param("162/2024 art. 13", "Están prohibidas.", Grade.NEEDS_REVIEW, id="meaning has to be read"),
        pytest.param("162/2024 art. 13", "", Grade.WRONG, id="empty answer"),
    ],
)
def test_only_safe_cases_are_graded(expected: str, answer: str, result: Grade) -> None:
    assert grade(expected, answer) is result
