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

    for name, questions in scoping.considerations.items():
        assert f"## **{name}**" in text
        for question in questions:
            assert f"- {question}" in text
    for outcome in scoping.expected_outcome:
        assert f"- {outcome}" in text
    for principle in scoping.guiding_principles:
        assert principle in text
    assert scoping._repr_markdown_() == text


def test_each_call_returns_a_fresh_copy():
    first = ml.problem_scoping()
    first.considerations["Data"].append("Extra question?")

    assert "Extra question?" not in ml.problem_scoping().considerations["Data"]
