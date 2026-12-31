import json
from pathlib import Path

import pytest

from mi_vecino.evaluation import Question
from mi_vecino.grading import Grade
from mi_vecino.report import Final, Graded, ReportError, final_grade, grade_run

PARTY = Question("¿Fiesta?", ("162/2024 art. 13",), ("Needs authorization",), ("Banned",))
FINE = Question("¿Multa?", ())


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


def write_run(folder: Path, question: str) -> tuple[Path, Path, Path]:
    answers, verdicts, questions = folder / "answers.jsonl", folder / "verdicts.jsonl", folder / "questions.toml"
    record = {
        "question": question,
        "articles": ["162/2024 art. 13"],
        "answer": "Pedí permiso.",
        "model": "m",
        "seconds": 1.5,
    }
    verdict = {"question": question, "answer": "Pedí permiso.", "fact": "Needs authorization", "stated": True}
    answers.write_text(json.dumps(record), encoding="utf-8")
    verdicts.write_text(json.dumps(verdict), encoding="utf-8")
    questions.write_text(
        '[[questions]]\ntext = "¿Fiesta?"\nexpected = ["162/2024 art. 13"]\nmust_say = ["Needs authorization"]\n',
        encoding="utf-8",
    )
    return answers, verdicts, questions


def test_saved_answers_are_joined_with_their_verdicts(tmp_path: Path) -> None:
    [graded] = grade_run(*write_run(tmp_path, "¿Fiesta?"))

    assert graded.final == Final(Grade.RIGHT)
    assert graded.had_articles


@pytest.mark.parametrize(
    ("expected", "had_articles"),
    [
        pytest.param(("a", "b"), True, id="every article was given"),
        pytest.param(("a", "z"), False, id="one is missing"),
        pytest.param((), False, id="no article answers"),
    ],
)
def test_model_had_the_articles_only_when_it_got_all_of_them(expected: tuple[str, ...], had_articles: bool) -> None:
    graded = Graded(Question("¿Fiesta y camión?", expected), ("a", "b", "c"), "No.", "m", 1.5, Final(Grade.WRONG))

    assert graded.had_articles is had_articles


def test_text_that_is_not_a_test_question_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="not one of our test questions"):
        grade_run(*write_run(tmp_path, "Vivo en la calle Palma y..."))
