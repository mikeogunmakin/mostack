from __future__ import annotations

from dataclasses import dataclass, field


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


class _Markdown(str):
    """A string that Jupyter shows as formatted markdown."""

    def _repr_markdown_(self) -> str:
        return str(self)


@dataclass
class Checklist:
    """Checklist for one stage: each consideration mapped to the questions to ask.

    ``summary`` says what the stage does, ``fundamental_questions`` maps each
    consideration to the one question behind it, ``expected_outcome`` lists what should be
    agreed by the end of the stage, and
    ``guiding_principles`` holds one markdown paragraph per item.

    ``headings`` overrides a consideration's heading, and ``subheadings`` maps a
    consideration to {question: sub-heading shown above that question}.
    """

    title: str
    stage: str
    summary: str
    fundamental_questions: dict[str, str]
    considerations: dict[str, list[str]]
    expected_outcome: list[str]
    guiding_principles: list[str]
    headings: dict[str, str] = field(default_factory=dict)
    subheadings: dict[str, dict[str, str]] = field(default_factory=dict)

    @property
    def mental_model(self) -> str:
        """The table of considerations and their fundamental questions, on its own."""
        rows = "\n".join(
            f"| **{name}** | {question} |" for name, question in self.fundamental_questions.items()
        )
        return _Markdown(
            "## **Mental model**\n\n| Category | Fundamental question |\n| --- | --- |\n" + rows
        )

    def __str__(self) -> str:
        blocks = [f"# **{self.title}**", self.summary, self.mental_model]
        for number, (name, questions) in enumerate(self.considerations.items(), start=1):
            blocks.append(f"## **{number}. {self.headings.get(name, name)}**")
            starts = self.subheadings.get(name, {})
            group: list[str] = []
            for question in questions:
                if question in starts:
                    if group:
                        blocks.append(_bullets(group))
                        group = []
                    blocks.append(f"### **{starts[question]}**")
                group.append(question)
            blocks.append(_bullets(group))
        blocks.append(
            "## **Expected outcome**\n\n"
            f"By the end of {self.stage}, there should be an agreed and documented "
            f"understanding of:\n\n{_bullets(self.expected_outcome)}"
        )
        blocks.append("\n\n".join(["## **Guiding principles**", *self.guiding_principles]))
        return "\n\n".join(blocks)

    def _repr_markdown_(self) -> str:
        return str(self)
