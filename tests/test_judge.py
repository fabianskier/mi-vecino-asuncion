import pytest

from mi_vecino.answer import ModelError
from mi_vecino.claude import Reply
from mi_vecino.judge import Verdict, judge_fact
from mi_vecino.models import Ask


def judge_with(ask: Ask) -> Verdict:
    return judge_fact(ask, "j", question="¿Fiesta?", answer="Pedí permiso.", kind="must", fact="Needs a permit")


@pytest.mark.parametrize(("reply", "stated"), [('{"states_fact": true}', True), ('{"states_fact": false}', False)])
def test_verdict_keeps_the_decision_and_its_cost(reply: str, stated: bool) -> None:
    verdict = judge_with(lambda _prompt: Reply(reply, 0.5))

    assert verdict == Verdict("¿Fiesta?", "Pedí permiso.", "must", "Needs a permit", stated, "j", 0.5)


def test_judge_sees_the_question_the_answer_and_one_fact() -> None:
    prompts: list[str] = []

    def ask(prompt: str) -> Reply:
        prompts.append(prompt)
        return Reply('{"states_fact": true}', 0.0)

    judge_with(ask)

    assert prompts == ["Question: ¿Fiesta?\n\nAnswer: Pedí permiso.\n\nFact: Needs a permit"]


@pytest.mark.parametrize("reply", ["yes", "{}", "[]", '{"states_fact": "yes"}'])
def test_reply_without_a_verdict_is_an_error(reply: str) -> None:
    with pytest.raises(ModelError, match="no verdict"):
        judge_with(lambda _prompt: Reply(reply, 0.0))
