from __future__ import annotations

from mostack.checklists._helpers import Checklist

_SUMMARY = (
    "Problem scoping establishes what needs to be solved, why it matters, whether it is "
    "worth solving, what the solution must support and the conditions under which it must "
    "operate."
)

_FUNDAMENTAL_QUESTIONS = {
    "Business objective": "What problem are we solving, why does it matter, and is ML justified?",
    "Functional requirements": "What must the system do?",
    "Success criteria": "How do we know the project has succeeded?",
    "Data": "What data is available, and is it sufficient and trustworthy?",
    "Scale": "How much must the system handle?",
    "Constraints": "Within what limits must the solution be delivered and operated?",
    "Performance": "How well, how quickly and how reliably must the system operate?",
    "Stakeholders and workflow": "Who is involved, and how will the solution be used?",
    "Project risks, privacy and ethics": "What could go wrong, and what safeguards are required?",
}

_CONSIDERATIONS = {
    "Business objective": (
        "What problem are we trying to solve?",
        "What decision or action will solving it change?",
        "What is it worth if it succeeds, and how would we estimate that?",
        "Why does it need solving now?",
        "How is the problem handled today?",
        "What previous attempts have been made to solve the problem, and what were their "
        "outcomes?",
        "Has the existing non-ML solution been sufficiently optimized?",
        "Is ML necessary, or would a simpler solution suffice?",
        "Is the expected improvement from ML sufficient to justify its additional "
        "development, operational and maintenance costs?",
    ),
    "Functional requirements": (
        "What functionality must the system support?",
        "What are the primary use cases?",
        "What would the ideal product or user experience look like, independently of the "
        "underlying technical solution?",
        "How will users interact with the system?",
        "What user feedback can the system capture?",
        "Which requirements are essential versus desirable?",
        "What is in scope and out of scope?",
    ),
    "Success criteria": (
        "Which business metrics should improve, and by how much?",
        "How are these metrics defined and calculated?",
        "What is the current baseline?",
        "Within what timeframe should the target improvement be achieved?",
        "What is the minimum improvement needed to justify deployment?",
        "Which metrics must not deteriorate?",
        "How will business success be validated?",
    ),
    "Data": (
        "What data sources are available, who owns them and how do we get access?",
        "Are the data sources trustworthy, and are their collection processes consistent "
        "and reliable?",
        "How much historical data is available?",
        "How frequently is new data available?",
        "Are labels or feedback available, and how reliable are they?",
        "How complete, accurate and representative is the data?",
        "Are we permitted to use the data for this purpose?",
    ),
    "Scale": (
        "How many users must the system support?",
        "How many items or entities must the system handle?",
        "What is the expected request volume?",
        "What are the average and peak workloads?",
        "How quickly are these volumes expected to grow?",
    ),
    "Constraints": (
        "What computing resources are available?",
        "Are there restrictions on where the system must operate: cloud, on-premises or "
        "on-device?",
        "What is the budget for building and running the system?",
        "Does the organization have the expertise and resources to build, deploy and "
        "maintain an ML solution?",
        "Does the system need to be explainable, and to whom?",
        "Which legal and regulatory requirements apply?",
        "When must the project be delivered, and is the deadline fixed or flexible?",
        "What are the target dates for key project milestones, such as MVP, experimentation "
        "and full rollout?",
    ),
    "Performance": (
        "How fast must predictions be?",
        "Are real-time predictions required?",
        "What are the throughput requirements?",
        "What are the availability and reliability requirements?",
        "How fresh must predictions be?",
        "How quickly must the system adapt to changes?",
        "What trade-offs between accuracy, latency and cost are acceptable?",
    ),
    "Stakeholders and workflow": (
        "Who owns the problem, and who signs off the solution?",
        "Who are the key stakeholders, and what are their roles and responsibilities?",
        "Who or what will use the system's output?",
        "How will the output be used to make decisions or take actions?",
        "Where does the system fit into the existing workflow?",
        "What existing systems must it integrate with?",
        "Who will be responsible for operating and maintaining it?",
    ),
    "Project risks, privacy and ethics": (
        "What are the main risks to project feasibility and delivery?",
        "Are there any critical dependencies, assumptions or uncertainties that could "
        "prevent success?",
        "What are the consequences of incorrect predictions?",
        "Are certain types of errors more costly than others?",
        "What privacy and data protection requirements apply?",
        "Could the system treat some groups unfairly?",
        "Could its outputs influence future behaviour or training data?",
        "Could the system be misused or manipulated?",
        "Is human oversight required?",
        "What should happen if the system fails or becomes unavailable?",
    ),
}

_EXPECTED_OUTCOME = (
    "The business problem, its value and justification for using ML.",
    "The desired product outcome, scope and functional requirements.",
    "The measurable success criteria.",
    "The available data, its reliability and initial feasibility.",
    "The expected scale and workload.",
    "The constraints and performance requirements.",
    "The organizational capabilities and available resources.",
    "The delivery deadline and project milestones.",
    "The stakeholders, responsibilities and operational workflow.",
    "The risks, dependencies and ethical considerations.",
    "Any outstanding assumptions and unresolved questions.",
)

_GUIDING_PRINCIPLES = (
    "Use this framework as a flexible checklist rather than a mandatory questionnaire. "
    "Not every question will be relevant to every project.",
    "Remain solution-agnostic wherever possible. Establish whether ML is justified rather "
    "than assuming it is the appropriate solution.",
    "Distinguish between discovering requirements and making technical decisions. The "
    "purpose of scoping is to establish the requirements that will guide subsequent "
    "decisions.",
    "Document the agreed requirements, constraints and assumptions before proceeding to "
    "ML problem framing.",
)


def problem_scoping() -> Checklist:
    """Return the considerations and questions for scoping a machine learning problem.

    Examples
    --------
    >>> scoping = problem_scoping()
    >>> print(scoping)  # doctest: +SKIP
    >>> scoping.considerations["Data"]  # doctest: +SKIP
    >>> scoping.mental_model  # doctest: +SKIP
    """
    return Checklist(
        title="Machine learning problem scoping",
        stage="problem scoping",
        summary=_SUMMARY,
        fundamental_questions=dict(_FUNDAMENTAL_QUESTIONS),
        considerations={name: list(questions) for name, questions in _CONSIDERATIONS.items()},
        expected_outcome=list(_EXPECTED_OUTCOME),
        guiding_principles=list(_GUIDING_PRINCIPLES),
    )
