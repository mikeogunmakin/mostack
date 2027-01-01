from __future__ import annotations

from mostack.checklists._helpers import Checklist

_SUMMARY = (
    "Data preparation involves understanding, validating, processing and transforming "
    "available data into reliable, relevant and appropriately represented datasets for model "
    "development, while investigating whether the data supports the ML problem formulation."
)

_FUNDAMENTAL_QUESTIONS = {
    "Exploratory data analysis": "What data do we have, what does it tell us, and does it "
    "support the ML problem formulation?",
    "Data engineering": "How do we make the data accessible, reliable, consistent and usable?",
    "Feature engineering": "How should we represent the available information to facilitate "
    "learning?",
    "Dataset construction and partitioning": "How do we construct datasets that enable "
    "reliable training and unbiased evaluation?",
}

# consideration -> sub-heading -> questions
_SECTIONS = {
    "Exploratory data analysis": {
        "Data inventory": [
            "What data do we actually have?",
            "What datasets, tables, variables and data types are available?",
            "What information does each dataset contain?",
            "Which information themes identified during problem framing are represented in "
            "the data?",
            "Is any potentially relevant information missing?",
            "How much historical data do we have?",
            "How was the data collected and generated?",
        ],
        "Data structure": [
            "How is the data organized?",
            "What is the granularity of each dataset?",
            "What does each observation represent?",
            "How are the datasets related?",
            "What identifiers and keys are available?",
            "Is the data structured, semi-structured or unstructured?",
        ],
        "Data quality": [
            "How complete, accurate, consistent and reliable is the data?",
            "Are there missing values, and what explains their absence?",
            "Are there duplicate or contradictory observations?",
            "Are there invalid values, anomalies or measurement errors?",
            "How reliable are the labels and ground truth?",
            "Has the data collection process changed over time?",
        ],
        "Data characteristics": [
            "What are the distributions and statistical properties of the variables?",
            "What is the distribution of the target variable?",
            "Is there class imbalance?",
            "Are there significant outliers or rare observations?",
            "Are there temporal patterns, trends or seasonality?",
            "Do data characteristics vary across populations, segments or time periods?",
        ],
        "Data relationships": [
            "How do variables relate to one another?",
            "How do potential inputs relate to the target?",
            "Are there linear or nonlinear relationships?",
            "Are there potentially meaningful interactions between variables?",
            "Are there redundant or highly correlated variables?",
            "Are observed relationships stable across populations and time periods?",
        ],
        "Representativeness": [
            "Does the data adequately represent the population and scenarios of interest?",
            "Are certain populations or scenarios underrepresented?",
            "Are there potential sampling or selection biases?",
            "Are there historical biases that could influence model behaviour?",
            "Is the historical data representative of the expected production environment?",
            "Are there significant differences in data distributions over time?",
        ],
        "Predictive power": [
            "Which information themes contain potentially useful predictive signals?",
            "Which variables appear to have predictive power for the target?",
            "How strong and consistent are these predictive signals?",
            "Could combinations of variables provide additional predictive power?",
            "Are the observed relationships likely to generalize to unseen data?",
            "Are any apparently predictive relationships potentially spurious?",
        ],
        "Learnability": [
            "Is there evidence that the target can be learned from the available inputs?",
            "Is there sufficient information to distinguish between different target "
            "outcomes?",
            "Is the available data sufficient in quantity, quality and diversity to support "
            "learning?",
            "How much uncertainty or noise exists in the target?",
            "Are there important factors influencing the target that are not captured in "
            "the data?",
            "Would additional data or information improve the learnability of the task?",
            "What hypotheses require validation through preliminary model experimentation?",
        ],
        "Target leakage": [
            "Does any input contain information about the target that would not "
            "legitimately be available at prediction time?",
            "Are any variables directly or indirectly derived from the target?",
            "Does the data contain information generated after the prediction should have "
            "been made?",
            "Could historical aggregations incorporate future information?",
            "Are any unusually strong predictive relationships indicative of potential "
            "leakage?",
            "Could the data collection or label generation process introduce leakage?",
        ],
        "Problem formulation validation": [
            "Does the available data support the ML objective established during problem "
            "framing?",
            "Are the proposed information themes relevant and adequately represented?",
            "Is the target definition appropriate given the available data?",
            "Are the observation window and prediction horizon supported by the data?",
            "Which assumptions established during problem framing are supported or "
            "contradicted?",
            "Does the ML problem formulation need to be revised?",
        ],
    },
    "Data engineering": {
        "Data extraction and ingestion": [
            "Where is the data stored?",
            "How should the data be extracted and ingested?",
            "How frequently should data be collected or refreshed?",
            "What data formats and interfaces need to be supported?",
            "How should historical and newly generated data be handled?",
        ],
        "Data integration": [
            "How should data from different sources be combined?",
            "What identifiers and keys should be used to join datasets?",
            "How should differences in granularity be handled?",
            "How should conflicting information across sources be resolved?",
            "How should data from different sources be aligned temporally?",
        ],
        "Data cleaning": [
            "How should missing values be handled?",
            "How should duplicate observations be handled?",
            "How should incorrect, invalid or inconsistent values be corrected?",
            "How should anomalies and outliers be handled?",
            "How should inconsistent formats, units and representations be standardized?",
            "Which observations should be retained, corrected or excluded?",
        ],
        "Data validation": [
            "What data quality requirements must be satisfied?",
            "What schema, data type, range and consistency checks are required?",
            "How should missing, invalid or unexpected data be detected?",
            "How should referential integrity between datasets be validated?",
            "How should changes in data schemas and distributions be detected?",
            "What should happen when data fails validation?",
        ],
        "Data processing and transformation": [
            "What processing and transformations are required to make the data usable?",
            "Is ETL or ELT more appropriate?",
            "What filtering, aggregation or restructuring is required?",
            "How should processing dependencies be managed?",
            "How can processing be performed efficiently at the expected scale?",
        ],
        "Temporal integrity and leakage prevention": [
            "How can point-in-time correctness be ensured?",
            "How can historical data be reconstructed as it existed at prediction time?",
            "How can future information be excluded from historical observations?",
            "Could joins, aggregations or transformations introduce target leakage?",
            "How should data availability delays and late-arriving data be handled?",
        ],
        "Data pipelines and reproducibility": [
            "How should data processing pipelines be organized and automated?",
            "How should datasets and transformations be versioned?",
            "How should data provenance and lineage be tracked?",
            "How can data processing be made reproducible?",
            "How should pipeline failures and data quality issues be detected and handled?",
            "How can consistency between development and production data processing be "
            "maintained?",
        ],
    },
    "Feature engineering": {
        "Feature identification": [
            "What features could be derived from the available information?",
            "How can the information themes established during problem framing be "
            "translated into potential features?",
            "Which findings from EDA can inform feature identification?",
            "What domain knowledge could inform feature identification?",
            "Which potential features are available at prediction time?",
        ],
        "Feature extraction and construction": [
            "How can useful information be extracted from the available data?",
            "What new features could be constructed from existing variables?",
            "What aggregations or historical summaries could be useful?",
            "Could interactions between variables provide additional information?",
            "How should temporal, sequential, spatial or contextual information be "
            "represented?",
            "What representations could capture relevant information from unstructured "
            "data?",
        ],
        "Feature transformation and representation": [
            "How should numerical variables be represented?",
            "How should categorical variables be encoded?",
            "How should missing values be represented or imputed?",
            "Are scaling, normalization or mathematical transformations required?",
            "Are embeddings or other learned representations appropriate?",
            "How should high-cardinality or high-dimensional information be represented?",
        ],
        "Feature predictive power": [
            "Which features contain useful predictive signals?",
            "Do engineered features provide additional predictive information?",
            "Do combinations of features improve predictive power?",
            "Are features redundant or highly correlated?",
            "Are predictive signals stable across populations and time periods?",
            "Do features improve performance on unseen data?",
        ],
        "Feature selection and dimensionality reduction": [
            "Which features should be retained or excluded?",
            "What feature selection methods are appropriate?",
            "Is dimensionality reduction necessary?",
            "What information could be lost through feature selection or dimensionality "
            "reduction?",
            "What trade-offs exist between predictive performance, complexity, "
            "interpretability and computational cost?",
        ],
        "Feature leakage prevention": [
            "Is each feature legitimately available at prediction time?",
            "Could any feature directly or indirectly reveal the target?",
            "Could feature construction or transformation introduce future information?",
            "Are data-dependent transformations fitted exclusively on the appropriate "
            "training data?",
            "Could target-based encoding or feature selection introduce leakage?",
            "Can the feature generation process be reproduced without access to future "
            "information?",
        ],
        "Feature operational feasibility": [
            "Can the features be reliably generated in production?",
            "How frequently must features be updated?",
            "What are the computational and storage costs of generating features?",
            "Are the features compatible with the latency and performance requirements?",
            "How stable are the features over time?",
            "How can consistency between training and serving be ensured?",
        ],
    },
    "Dataset construction and partitioning": {
        "Dataset construction": [
            "What constitutes a single observation in the ML dataset?",
            "How should inputs and targets be aligned?",
            "How should labels be constructed according to the target definition?",
            "How should observation windows and prediction horizons be implemented?",
            "What inclusion and exclusion criteria should be applied?",
            "How should ambiguous, missing or unobservable target outcomes be handled?",
            "How should incomplete observation periods be handled?",
        ],
        "Sampling and representativeness": [
            "Should all available observations be used, or is sampling required?",
            "What sampling strategy is appropriate?",
            "How should class imbalance be handled?",
            "How can relevant populations and scenarios be adequately represented?",
            "Could the sampling strategy introduce bias?",
            "How can the evaluation dataset remain representative of the intended "
            "production environment?",
        ],
        "Dataset partitioning": [
            "How should the data be divided into training, validation and test datasets?",
            "What proportions or time periods should be allocated to each dataset?",
            "Is random, stratified, group-based or temporal splitting appropriate?",
            "Are there dependencies between observations that must be considered?",
            "Should cross-validation be used, and what strategy is appropriate?",
            "Does the partitioning strategy reflect how the model will encounter unseen "
            "data in production?",
        ],
        "Leakage and contamination prevention": [
            "Could information leak between training, validation and test datasets?",
            "Could duplicate or related observations appear across partitions?",
            "Could temporal dependencies introduce future information into training?",
            "Are preprocessing, resampling and feature selection performed exclusively on "
            "the appropriate training partition?",
            "Is the test dataset protected from model development and tuning decisions?",
            "Does the partitioning strategy enable a trustworthy estimate of "
            "generalization performance?",
        ],
        "Dataset validation and reproducibility": [
            "Do the constructed datasets satisfy the expected schema and quality "
            "requirements?",
            "Are the inputs and targets correctly aligned?",
            "Are the distributions and characteristics of each partition understood?",
            "Are the datasets sufficiently large to support reliable training and "
            "evaluation?",
            "How should dataset versions and partitioning decisions be documented?",
            "Can the datasets and their partitions be reproduced?",
        ],
    },
}

_EXPECTED_OUTCOME = (
    "The available datasets, their contents, structure and characteristics.",
    "The quality, completeness and reliability of the data.",
    "The distributions and relationships within the data.",
    "The representativeness of the data and potential sources of bias.",
    "The potential predictive power of the available information.",
    "The preliminary evidence supporting the learnability of the ML task.",
    "The assumptions established during problem framing that are supported, contradicted or "
    "remain unvalidated.",
    "The identified sources of target leakage and measures taken to prevent them.",
    "The data cleaning, validation, integration and transformation processes.",
    "The reproducible data processing pipelines.",
    "The engineered features and the rationale for their inclusion.",
    "The feature transformations and representations.",
    "The availability and operational feasibility of features at prediction time.",
    "The dataset construction, sampling and partitioning strategies.",
    "The prepared training, validation and test datasets.",
    "The outstanding data limitations, assumptions and unresolved questions.",
)

_GUIDING_PRINCIPLES = (
    "Use this framework as a flexible checklist rather than a mandatory questionnaire. "
    "Not every question will be relevant to every ML task.",
    "Maintain alignment with the ML objective, target definition, input themes and "
    "evaluation criteria established during problem framing.",
    "Distinguish between understanding the data, making the data usable and representing "
    "information for learning. These are related but serve different purposes.",
    "Treat predictive power and learnability as empirical questions. Statistical "
    "relationships identified during EDA provide preliminary evidence, but predictive "
    "performance and generalization must be validated through model experimentation.",
    "Distinguish between predictive relationships and causal relationships. A feature can "
    "have predictive power without having a causal relationship with the target.",
    "Treat leakage prevention as a fundamental consideration throughout data preparation, "
    "rather than as an isolated validation activity.",
    "Establish appropriate dataset partitions before conducting target-informed feature "
    "selection, resampling or fitting data-dependent transformations. Keep the test dataset "
    "isolated from development decisions.",
    "Consider production requirements when preparing data and engineering features. "
    "Information that is useful during development must also be legitimately and reliably "
    "available at prediction time.",
    "Treat data preparation as an iterative rather than strictly sequential process. "
    "Findings during EDA, feature engineering or model experimentation may require "
    "revisiting earlier activities, problem framing or even problem scoping.",
    "Prioritize reproducibility, traceability and consistency throughout data preparation.",
    "Document the findings, decisions, transformations, assumptions and limitations before "
    "proceeding to model development.",
)


def data_preparation() -> Checklist:
    """Return the considerations and questions for preparing data for machine learning.

    Examples
    --------
    >>> preparation = data_preparation()
    >>> print(preparation)  # doctest: +SKIP
    >>> preparation.considerations["Feature engineering"]  # doctest: +SKIP
    >>> preparation.mental_model  # doctest: +SKIP
    """
    return Checklist(
        title="Machine learning data preparation",
        stage="data preparation",
        summary=_SUMMARY,
        fundamental_questions=dict(_FUNDAMENTAL_QUESTIONS),
        considerations={
            name: [question for group in groups.values() for question in group]
            for name, groups in _SECTIONS.items()
        },
        expected_outcome=list(_EXPECTED_OUTCOME),
        guiding_principles=list(_GUIDING_PRINCIPLES),
        headings={"Exploratory data analysis": "Exploratory data analysis (EDA)"},
        subheadings={
            name: {group[0]: subheading for subheading, group in groups.items()}
            for name, groups in _SECTIONS.items()
        },
    )
