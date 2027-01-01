from mostack.frameworks import machine_learning as ml


def test_considerations_are_in_order():
    assert list(ml.problem_scoping().considerations) == [
        "Business objective",
        "Functional requirements",
        "Success criteria",
        "Data",
        "Scale",
        "Constraints",
        "Performance",
        "Stakeholders and workflow",
        "Project risks, privacy and ethics",
    ]


def test_markdown_contains_all_content():
    scoping = ml.problem_scoping()
    text = str(scoping)

    assert scoping.summary in text
    assert scoping.mental_model in text
    for number, (name, questions) in enumerate(scoping.considerations.items(), start=1):
        assert f"## **{number}. {name}**" in text
        for question in questions:
            assert f"- {question}" in text
    for outcome in scoping.expected_outcome:
        assert f"- {outcome}" in text
    for principle in scoping.guiding_principles:
        assert principle in text
    assert scoping._repr_markdown_() == text


def test_mental_model_can_be_viewed_on_its_own():
    scoping = ml.problem_scoping()
    table = scoping.mental_model

    assert list(scoping.fundamental_questions) == list(scoping.considerations)
    for name, question in scoping.fundamental_questions.items():
        assert f"| **{name}** | {question} |" in table
    assert "Expected outcome" not in table
    assert table._repr_markdown_() == table


def test_each_call_returns_a_fresh_copy():
    first = ml.problem_scoping()
    first.considerations["Data"].append("Extra question?")

    assert "Extra question?" not in ml.problem_scoping().considerations["Data"]
