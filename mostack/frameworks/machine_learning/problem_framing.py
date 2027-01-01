from __future__ import annotations

from copy import deepcopy

from mostack.frameworks._helpers import Framework

_SUMMARY = (
    "Problem framing translates the business problem and requirements established during "
    "problem scoping into a well-defined, learnable and measurable ML task."
)

_FUNDAMENTAL_QUESTIONS = {
    "ML objective": "What should the model accomplish?",
    "Input definition": "What information can the model use?",
    "Target definition": "What should the model learn to predict?",
    "Output definition": "What should the model return?",
    "ML category": "What type of learning problem is this?",
    "Model evaluation": "How do we know the model is good enough?",
}

_CONSIDERATIONS = {
    "ML objective": [
        "How can the business objective be translated into a well-defined ML objective?",
        "What exactly should the model predict, estimate, rank or generate?",
        "Is the objective something that an ML model can learn to accomplish?",
        "How does achieving the ML objective contribute to the desired business and product "
        "outcomes?",
        "How will the model's output support the intended business decision or action?",
        "Could achieving the ML objective lead to unintended business outcomes?",
        "What alternative ML objectives could address the same problem?",
        "What are the advantages, disadvantages and trade-offs of each objective?",
        "Which ML objective best serves the business objective?",
    ],
    "Input and output definition": [
        "What is the entity being predicted for: user, transaction, session, product, etc.?",
        "What does a single prediction represent?",
        "At what level of granularity should predictions be made?",
        "What are the potential high-level inputs to the ML system?",
        "What themes or categories of information are potentially relevant to the ML task?",
        "What is the rationale for considering each theme or category of information?",
        "What information is available at prediction time?",
        "What information is permissible to use?",
        "Are there any known restrictions on what information the model can use?",
        "What is the target variable or desired learning outcome?",
        "How is the target precisely defined?",
        "How is ground truth established and obtained?",
        "Can the target be directly observed, or is a proxy required?",
        "Does the target accurately represent the desired business outcome?",
        "How should ambiguous, missing or unobservable outcomes be treated?",
        "What should the model return?",
        "What form should the model output take: class, probability, vector of "
        "probabilities, score, ranking, numerical estimate or generated content?",
        "What are the valid output values, dimensions, units and ranges?",
        "How will the output be interpreted and used?",
        "At what point in time is the prediction made?",
        "What historical observation window is relevant?",
        "What is the prediction horizon?",
        "Over what period is the target outcome measured?",
        "How long does it take for ground truth to become available?",
        "What are the inputs and outputs of the overall ML system?",
        "If multiple ML tasks are required, what are the inputs and outputs of each task?",
        "How do the outputs of each task contribute to the overall ML objective?",
        "Are there alternative ways to define the inputs and outputs, and what are their "
        "trade-offs?",
    ],
    "ML category": [
        "Is the problem best addressed using predictive ML, generative AI or a combination of "
        "both?",
        "Is the problem best formulated as supervised, unsupervised, semi-supervised, "
        "self-supervised or reinforcement learning?",
        "What type of ML task is most appropriate: classification, regression, ranking, "
        "forecasting, clustering, generation, etc.?",
        "If classification is appropriate, is it binary, multiclass or multilabel?",
        "Can the problem be formulated as a single task, or does it require multiple tasks?",
        "What alternative ML task formulations could achieve the same objective?",
        "What are the advantages, disadvantages and trade-offs of each formulation?",
        "What assumptions and limitations does each formulation introduce?",
        "Under what conditions might the formulation no longer be valid?",
        "Which formulation best supports the ML objective and satisfies the requirements "
        "established during problem scoping?",
    ],
    "Model evaluation": [
        "Which offline evaluation metrics are appropriate for the chosen ML objective and task?",
        "How are these metrics defined and calculated?",
        "Why are these metrics appropriate?",
        "Which types of model errors matter most, and how should they be reflected in the "
        "evaluation metrics?",
        "What baseline should the model be evaluated against?",
        "What minimum model performance is required?",
        "What improvement over the baseline would justify using the model?",
        "Should performance be evaluated separately across particular populations, segments or "
        "scenarios?",
        "How do the model evaluation metrics relate to the business success criteria?",
        "Could the model perform well on its evaluation metrics while failing to achieve the "
        "business objective?",
        "Could proxy targets or evaluation metrics create unintended incentives?",
    ],
}

_EXPECTED_OUTCOME = (
    "The ML objective and its relationship to the business objective.",
    "The alternative ML objectives considered and their trade-offs.",
    "The unit and granularity of prediction.",
    "The expected model inputs and their availability.",
    "The target definition and source of ground truth.",
    "The expected model outputs and their interpretation.",
    "The prediction timing, observation window and prediction horizon.",
    "The hypothesized predictive signals and learnability of the problem.",
    "The system-level and task-level inputs and outputs.",
    "The chosen ML category and task formulation.",
    "The model evaluation metrics, baselines and acceptance criteria.",
    "The alignment between model performance and business success.",
    "The assumptions, limitations and potential failure modes of the chosen formulation.",
    "Any outstanding assumptions and unresolved questions.",
)

_GUIDING_PRINCIPLES = (
    "Use this framework as a flexible checklist rather than a mandatory questionnaire. "
    "Not every question will be relevant to every ML task.",
    "Consider alternative ML objectives, input-output definitions and task formulations "
    "before committing to one. The most obvious ML task is not necessarily the one that "
    "best serves the business objective.",
    "Distinguish between the ML objective, target and model output. They are closely "
    "related but serve different purposes.",
    "Treat assumptions about predictive power and learnability as hypotheses to be "
    "validated through subsequent data exploration and experimentation.",
    "Ensure that the ML objective, target definition and evaluation metrics are aligned "
    "with the business objectives and requirements established during problem scoping.",
    "Document the agreed problem formulation, evaluation criteria, assumptions and "
    "limitations before proceeding to subsequent stages.",
)


def problem_framing() -> Framework:
    """Return the considerations and questions for framing a machine learning problem.

    Examples
    --------
    >>> framing = problem_framing()
    >>> print(framing)  # doctest: +SKIP
    >>> framing.considerations["ML category"]  # doctest: +SKIP
    >>> framing.mental_model  # doctest: +SKIP
    """
    return Framework(
        title="Machine learning problem framing",
        stage="problem framing",
        summary=_SUMMARY,
        fundamental_questions=dict(_FUNDAMENTAL_QUESTIONS),
        considerations=deepcopy(_CONSIDERATIONS),
        expected_outcome=list(_EXPECTED_OUTCOME),
        guiding_principles=list(_GUIDING_PRINCIPLES),
    )
