from mi_vecino.corpus import Article
from mi_vecino.search import Hit, search


def article(number: str, text: str) -> Article:
    return Article(ordinance="1/2020", number=number, page=1, text=text)


HORNS = article("1", "Queda prohibido el uso de bocinas.")
PARTIES = article("2", "Las fiestas y los cumpleaños necesitan autorización.")


def test_article_sharing_more_words_comes_first() -> None:
    hits = search("fiestas cumpleaños bocinas", [HORNS, PARTIES], limit=5)

    assert hits == [Hit(PARTIES, 2), Hit(HORNS, 1)]


def test_case_accents_and_punctuation_are_ignored() -> None:
    assert search("¿AUTORIZACION?", [PARTIES], limit=5) == [Hit(PARTIES, 1)]


def test_repeated_word_counts_once() -> None:
    assert search("bocinas bocinas", [HORNS], limit=5) == [Hit(HORNS, 1)]


def test_article_without_shared_words_is_left_out() -> None:
    assert search("bocinas", [HORNS, PARTIES], limit=5) == [Hit(HORNS, 1)]


def test_limit_keeps_only_the_best() -> None:
    assert search("fiestas cumpleaños bocinas", [HORNS, PARTIES], limit=1) == [Hit(PARTIES, 2)]
