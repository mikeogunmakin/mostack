from __future__ import annotations

from mostack.frameworks._helpers import ProblemScoping

_CONSIDERATIONS = {
    "Business objective": (
        "What decision or action will this work change?",
        "What is it worth if it succeeds, and how would you estimate that?",
        "Why does it need solving now?",
        "How is the problem handled today?",
    ),
    "Problem framing": (
        "Is ML needed, or would a rule or simple analysis be enough?",
        "What exactly is being predicted or generated?",
        "What type of task is it (classification, regression, ranking, forecasting, etc.)?",
        "What is the unit of prediction (user, order, session, etc.)?",
        "When is the prediction made, and what is known at that moment?",
    ),
    "Success metrics": (
        "Which business metric should move, and by how much?",
        "Which model metric best reflects that business metric?",
        "What is the baseline to beat?",
        "What is the minimum performance needed to ship?",
    ),
    "Data": (
        "What data exists, who owns it and how do you get access?",
        "Are labels available, and how reliable are they?",
        "How complete and accurate is the data?",
        "Could any feature leak information from after the prediction time?",
        "Does the data represent the population the model will serve, and may it be used?",
    ),
    "Constraints": (
        "How fast must predictions be: batch or real time?",
        "What is the budget for building and running the solution?",
        "Do predictions need to be explainable, and to whom?",
        "Which legal, regulatory or privacy rules apply?",
        "When is it needed?",
    ),
    "Stakeholders and deployment": (
        "Who owns the problem, and who signs off the solution?",
        "Who or what will use the output, and in which system or process?",
        "How will performance and data drift be monitored?",
        "Who maintains the model, and how often should it be retrained?",
    ),
    "Risks and ethics": (
        "What does a wrong prediction cost, and are false positives or false negatives worse?",
        "Could the model treat some groups unfairly?",
        "Could its predictions influence the data it is later trained on?",
        "What is the fallback if the model fails or is switched off?",
    ),
}


def problem_scoping() -> ProblemScoping:
    """Return the considerations and questions for scoping a machine learning problem.

    Examples
    --------
    >>> scoping = problem_scoping()
    >>> print(scoping)  # doctest: +SKIP
    >>> scoping.considerations["Data"]  # doctest: +SKIP
    """
    return ProblemScoping(
        title="Machine learning problem scoping",
        considerations={name: list(questions) for name, questions in _CONSIDERATIONS.items()},
    )
