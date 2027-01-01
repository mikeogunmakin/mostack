from __future__ import annotations

from dataclasses import dataclass


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


@dataclass
class ProblemScoping:
    """Problem-scoping checklist: each consideration mapped to the questions to ask.

    ``expected_outcome`` lists what should be agreed by the end of scoping, and
    ``guiding_principles`` holds one markdown paragraph per item.
    """

    title: str
    considerations: dict[str, list[str]]
    expected_outcome: list[str]
    guiding_principles: list[str]

    def __str__(self) -> str:
        blocks = [f"# **{self.title}**"]
        for name, questions in self.considerations.items():
            blocks.append(f"## **{name}**\n\n{_bullets(questions)}")
        blocks.append(
            "## **Expected outcome**\n\n"
            "By the end of problem scoping, there should be an agreed and documented "
            f"understanding of:\n\n{_bullets(self.expected_outcome)}"
        )
        blocks.append("\n\n".join(["## **Guiding principles**", *self.guiding_principles]))
        return "\n\n".join(blocks)

    def _repr_markdown_(self) -> str:
        return str(self)
