import pytest

from mi_vecino.answer import INSTRUCTIONS
from mi_vecino.corpus import Article, Corpus, Status
from mi_vecino.modes import Mode, instructions, searchable, shown_statuses

OLD = Article("1/2020", "8", 3, "No hace falta permiso.")
NEW = Article("2/2024", "13", 21, "Hace falta permiso.")
CORPUS = Corpus((OLD, NEW), {"1/2020": Status.REPEALED, "2/2024": Status.IN_FORCE})


@pytest.mark.parametrize(
    ("mode", "articles"), [(Mode.IGNORE, (OLD, NEW)), (Mode.TELL, (OLD, NEW)), (Mode.FILTER, (NEW,))]
)
def test_only_the_filter_keeps_repealed_articles_out_of_the_search(mode: Mode, articles: tuple[Article, ...]) -> None:
    assert searchable(CORPUS, mode) == articles


@pytest.mark.parametrize(("mode", "told"), [(Mode.IGNORE, False), (Mode.TELL, True), (Mode.FILTER, False)])
def test_model_hears_about_the_status_only_when_told(mode: Mode, told: bool) -> None:
    assert (shown_statuses(CORPUS, mode) == CORPUS.statuses) is told
    assert (instructions(mode) != INSTRUCTIONS) is told
