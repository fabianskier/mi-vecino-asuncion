import json

import pytest

from mi_vecino.answer import ModelError
from mi_vecino.claude import Reply
from mi_vecino.corpus import Article
from mi_vecino.support import Support, check_support

POOL = Article("1/2020", "5", 1, "La pileta cierra a las 22:00.")
ANSWER = "La pileta cierra a las 22:00. Consultá en la portería."


def check(reply: str) -> Support:
    return check_support(lambda _prompt: Reply(reply, 0.5), "¿Hasta qué hora abre?", [POOL], ANSWER)


@pytest.mark.parametrize("unsupported", [(), ("Consultá en la portería.",)], ids=["all backed", "one invented"])
def test_parts_without_support_are_returned_with_the_cost(unsupported: tuple[str, ...]) -> None:
    assert check(json.dumps({"unsupported": unsupported})) == Support(unsupported, 0.5)


def test_checker_sees_the_articles_the_question_and_the_answer() -> None:
    prompts: list[str] = []

    def ask(prompt: str) -> Reply:
        prompts.append(prompt)
        return Reply('{"unsupported": []}', 0.0)

    check_support(ask, "¿Hasta qué hora abre?", [POOL], ANSWER)

    [prompt] = prompts
    assert POOL.text in prompt
    assert "Question: ¿Hasta qué hora abre?" in prompt
    assert prompt.endswith(f"Answer: {ANSWER}")


@pytest.mark.parametrize("quote", ["Consultá en la comisaría.", " "], ids=["not in the answer", "blank"])
def test_quote_that_is_not_in_the_answer_is_an_error(quote: str) -> None:
    with pytest.raises(ModelError, match="not in the answer"):
        check(json.dumps({"unsupported": [quote]}))


@pytest.mark.parametrize("reply", ["no", "{}", "[]", '{"unsupported": "all"}', '{"unsupported": [1]}'])
def test_reply_without_a_list_of_quotes_is_an_error(reply: str) -> None:
    with pytest.raises(ModelError, match="no readable list"):
        check(reply)
