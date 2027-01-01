from mostack.checklists import machine_learning as ml


def test_markdown_contains_all_content():
    framing = ml.problem_framing()
    text = str(framing)

    assert framing.summary in text
    assert framing.mental_model in text
    assert "By the end of problem framing," in text
    for number, (name, questions) in enumerate(framing.considerations.items(), start=1):
        assert f"## **{number}. {name}**" in text
        for question in questions:
            assert f"- {question}" in text
    for item in framing.expected_outcome + framing.guiding_principles:
        assert item in text


def test_each_call_returns_a_fresh_copy():
    first = ml.problem_framing()
    first.considerations["Input and output definition"].append("Extra?")

    second = ml.problem_framing()
    assert "Extra?" not in second.considerations["Input and output definition"]
