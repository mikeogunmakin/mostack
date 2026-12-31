from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProblemScoping:
    """Problem-scoping checklist: each consideration mapped to the questions to ask."""

    title: str
    considerations: dict[str, list[str]]

    def __str__(self) -> str:
        blocks = [f"# {self.title}"]
        for name, questions in self.considerations.items():
            bullets = "\n".join(f"- {question}" for question in questions)
            blocks.append(f"## {name}\n\n{bullets}")
        return "\n\n".join(blocks)

    def _repr_markdown_(self) -> str:
        return str(self)
