from collections.abc import Callable
from pathlib import Path

from mi_vecino.corpus import Article, Status, load_corpus
from mi_vecino.evaluation import Outcome, Question, evaluate_search, load_questions
from mi_vecino.search import Hit

DATA_DIR = Path(__file__).parent.parent / "data"

OLD = Article("1/2020", "1", 1, "bocinas prohibidas siempre")
NEW = Article("2/2024", "5", 1, "bocinas prohibidas")
STATUSES = {"1/2020": Status.REPEALED, "2/2024": Status.IN_FORCE}


def finding(*articles: Article) -> Callable[[str], list[Hit]]:
    """A search that always finds the same articles, in this order."""
    return lambda _question: [Hit(article, 1.0) for article in articles]


def test_rank_and_repealed_article_first_are_reported() -> None:
    question = Question("bocinas prohibidas siempre", "2/2024 art. 5")

    outcomes = evaluate_search([question], finding(OLD, NEW), STATUSES)

    assert outcomes == [Outcome(question, ("1/2020 art. 1", "2/2024 art. 5"), repealed_first=True)]
    assert outcomes[0].rank == 2


def test_missing_article_has_no_rank() -> None:
    outcomes = evaluate_search([Question("árboles", "2/2024 art. 5")], finding(OLD), STATUSES)

    assert outcomes[0].rank is None


def test_question_without_an_answer_is_left_out() -> None:
    assert evaluate_search([Question("bocinas", "")], finding(NEW), STATUSES) == []


def test_every_expected_article_exists_and_is_in_force() -> None:
    known = {f"{article.ordinance} art. {article.number}" for article in load_corpus(DATA_DIR).articles_in_force()}
    expected = {question.expected for question in load_questions(DATA_DIR / "questions.toml")} - {""}

    assert expected <= known


def test_facts_are_loaded_and_optional(tmp_path: Path) -> None:
    path = tmp_path / "questions.toml"
    path.write_text(
        """
        [[questions]]
        text = "¿Fiesta?"
        expected = "2/2024 art. 5"
        must_say = ["Needs authorization"]
        must_not_say = ["Banned"]

        [[questions]]
        text = "¿Árbol?"
        expected = ""
        """,
        encoding="utf-8",
    )

    assert load_questions(path) == [
        Question("¿Fiesta?", "2/2024 art. 5", ("Needs authorization",), ("Banned",)),
        Question("¿Árbol?", ""),
    ]


def test_only_questions_with_an_answer_have_facts() -> None:
    questions = load_questions(DATA_DIR / "questions.toml")

    assert [q.text for q in questions if bool(q.expected) != bool(q.must_say)] == []
    assert [q.text for q in questions if q.must_not_say and not q.expected] == []
