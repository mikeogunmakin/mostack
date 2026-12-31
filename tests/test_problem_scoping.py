from mostack.frameworks import machine_learning as ml


def test_every_consideration_has_three_to_five_questions():
    scoping = ml.problem_scoping()

    assert len(scoping.considerations) == 7
    for questions in scoping.considerations.values():
        assert 3 <= len(questions) <= 5


def test_markdown_contains_every_consideration_and_question():
    scoping = ml.problem_scoping()
    text = str(scoping)

    for name, questions in scoping.considerations.items():
        assert f"## {name}" in text
        for question in questions:
            assert f"- {question}" in text
    assert scoping._repr_markdown_() == text


def test_each_call_returns_a_fresh_copy():
    first = ml.problem_scoping()
    first.considerations["Data"].append("Extra question?")

    assert "Extra question?" not in ml.problem_scoping().considerations["Data"]
