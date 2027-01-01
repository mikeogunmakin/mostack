from mostack.checklists import machine_learning as ml
from mostack.checklists.machine_learning.data_preparation import _SECTIONS


def test_markdown_contains_all_content_in_order():
    preparation = ml.data_preparation()
    text = str(preparation)

    expected = [preparation.summary, preparation.mental_model]
    for number, (name, groups) in enumerate(_SECTIONS.items(), start=1):
        expected.append(f"## **{number}. {preparation.headings.get(name, name)}**")
        for subheading, questions in groups.items():
            expected.append(f"### **{subheading}**")
            expected.extend(f"- {question}" for question in questions)
    expected.extend(preparation.expected_outcome + preparation.guiding_principles)

    position = 0
    for item in expected:
        position = text.index(item, position) + len(item)


def test_mental_model_matches_considerations():
    preparation = ml.data_preparation()

    assert list(preparation.fundamental_questions) == list(preparation.considerations)
