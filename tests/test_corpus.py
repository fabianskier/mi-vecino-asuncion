from pathlib import Path

import pytest

from mi_vecino.corpus import Article, Corpus, CorpusError, Status, load_corpus

DATA_DIR = Path(__file__).parent.parent / "data"


def ordinance(id: str, status: str, reviewed_on: str | None = "2026-12-29") -> str:
    review = f"reviewed_on = {reviewed_on}\n" if reviewed_on else ""
    return f'[[ordinances]]\nid = "{id}"\nstatus = "{status}"\n{review}'


def write_register(data_dir: Path, *entries: str) -> None:
    (data_dir / "ordinances.toml").write_text("\n".join(entries), encoding="utf-8")


def test_repository_data_loads() -> None:
    corpus = load_corpus(DATA_DIR)

    assert {article.ordinance for article in corpus.articles} == {"162/2024", "183/2004", "426/2014"}


def test_reviewed_status_is_kept(tmp_path: Path) -> None:
    write_register(tmp_path, ordinance("1/2020", "in_force"))

    assert load_corpus(tmp_path).statuses == {"1/2020": Status.IN_FORCE}


def test_status_without_review_is_unknown(tmp_path: Path) -> None:
    write_register(tmp_path, ordinance("1/2020", "in_force", reviewed_on=None))

    assert load_corpus(tmp_path).statuses == {"1/2020": Status.UNKNOWN}


def test_repealed_ordinance_cannot_be_in_force(tmp_path: Path) -> None:
    relation = '[[relations]]\nsource = "2/2024"\naction = "repeals"\ntarget = "1/2020"\nevidence = "art. 9"\n'
    write_register(tmp_path, ordinance("1/2020", "in_force"), ordinance("2/2024", "in_force"), relation)

    with pytest.raises(CorpusError, match="1/2020 is in force, but 2/2024 repeals it"):
        load_corpus(tmp_path)


def test_ordinance_listed_twice_is_rejected(tmp_path: Path) -> None:
    write_register(tmp_path, ordinance("1/2020", "in_force"), ordinance("1/2020", "repealed"))

    with pytest.raises(CorpusError, match="1/2020 is listed twice"):
        load_corpus(tmp_path)


def test_only_articles_confirmed_as_in_force_are_kept() -> None:
    current = Article("2/2024", "1", 1, "current")
    repealed = Article("1/2020", "1", 1, "repealed")
    unknown = Article("3/1956", "1", 1, "unknown")
    statuses = {"2/2024": Status.IN_FORCE, "1/2020": Status.REPEALED, "3/1956": Status.UNKNOWN}

    assert Corpus((repealed, current, unknown), statuses).articles_in_force() == (current,)


def test_article_that_nobody_compared_with_the_pdf_is_left_out(tmp_path: Path) -> None:
    write_register(tmp_path, ordinance("1/2020", "in_force"))
    (tmp_path / "articles").mkdir()
    (tmp_path / "articles" / "1-2020.toml").write_text(
        """
        ordinance = "1/2020"

        [[articles]]
        number = "1"
        page = 1
        reviewed_on = 2026-12-29
        text = "compared"

        [[articles]]
        number = "2"
        page = 1
        text = "not compared yet"
        """,
        encoding="utf-8",
    )

    assert load_corpus(tmp_path).articles == (Article("1/2020", "1", 1, "compared"),)
