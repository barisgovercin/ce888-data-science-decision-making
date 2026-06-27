# Agentic Data Scientist - Deliverable 1

**Dataset-Agnostic EDA & Planning Layer**

------------------------------------------------------------------------

## 1. Overview

This deliverable implements the **planning layer** of an agentic data
scientist capable of performing automated exploratory data analysis
(EDA) on any uploaded CSV dataset.

The system:

-   Profiles the dataset
-   Extracts structured decision signals
-   Infers the most likely target column
-   Determines whether the task is classification or regression
-   Exports a structured JSON summary for downstream planning

The objective is not to replicate full human EDA, but to extract
interpretable statistical signals and apply structured reasoning to
simulate autonomous data scientist behaviour.

------------------------------------------------------------------------

## 2. Key Findings from EDA

The agent was tested on structured tabular datasets (e.g., retail-style
and numeric scientific datasets). The system successfully:

-   Identified dataset shape and feature composition
-   Distinguished numeric, categorical, and datetime-like columns
-   Detected ID-like columns using high uniqueness ratio
-   Measured missingness at both column and dataset levels
-   Inferred a plausible target column using a normalized scoring
    mechanism
-   Correctly classified the problem type (classification or regression)

Example observed behaviours:

-   High-uniqueness columns such as `order_id` were flagged as ID-like.
-   Columns with discrete numeric values (e.g., ratings) were correctly
    inferred as classification targets.
-   Continuous numeric columns with high uniqueness were identified as
    regression-like.

The scoring system remained stable across datasets of varying size and
structure due to normalization between 0 and 1.

------------------------------------------------------------------------

## 3. Dataset Challenges Identified

During automated profiling, the agent detected several common modelling
challenges:

-   **ID-like columns** that could mislead target inference
-   **Class imbalance** in classification tasks
-   **High-cardinality categorical features**
-   **Fully numeric datasets** without obvious semantic cues
-   **Potential missingness risk**, categorized as low, moderate, or
    high

These challenges are logged in the JSON output and will influence
downstream modelling decisions.

------------------------------------------------------------------------

## 4. Target Scoring and Decision Strategy

Each column is assigned a **normalized target score (0-1)** based on
multiple signals.

### Signals Extracted

-   Semantic hints in column name (e.g., *target, label, class, quality,
    rating, score*)
-   Classification-like behaviour (low uniqueness ratio)
-   Regression-like behaviour (high uniqueness ratio)
-   Missing value percentage
-   ID-like behaviour (very high uniqueness)

### Scoring Policy

Positive signals increase the score, while risk factors (missingness and
ID-like behaviour) decrease it.

All components are normalized between 0 and 1 and combined using a
weighted linear scoring mechanism.

A **rejection mechanism** is applied:

> If the highest target score does not exceed a confidence threshold,
> the agent refrains from inferring a target.

This prevents unreliable automatic decisions on unsupervised datasets.

------------------------------------------------------------------------

## 5. Problem Type Inference

After selecting a target, the agent determines whether the task is:

-   **Classification**
-   **Regression**

Decision logic:

-   Categorical or low-uniqueness numeric targets => Classification
-   High-uniqueness numeric targets => Regression

Additionally, classification tasks trigger imbalance analysis via class
frequency ratios.

------------------------------------------------------------------------

## 6. Structured JSON Output

All decision signals are exported in a structured JSON format,
including:

-   Dataset shape
-   Feature type breakdown
-   Missingness statistics
-   ID-like columns
-   Selected target and confidence score
-   Problem type
-   Class imbalance ratio (if applicable)
-   Automated notes describing modelling risks

This JSON file serves as the **planning input layer** for subsequent
agentic modules.

------------------------------------------------------------------------

## 7. Proposed Agentic Plan for Final Project

In the final project, the agent will extend from static planning toward
adaptive decision-making.

### Signals to be Used

-   Class imbalance ratio
-   Missingness levels
-   Feature cardinality
-   ID-like detection
-   Target confidence score
-   Model validation metrics

### Decision Rules

-   If class imbalance ratio exceeds a threshold => apply re-weighting or
    resampling
-   If high missingness detected => trigger imputation strategy
    selection
-   If overfitting detected => apply regularisation or feature reduction
-   If low target confidence => reconsider target inference

------------------------------------------------------------------------

## 8. Reflection and Re-Planning Triggers

Future reflection mechanisms may include:

-   Validation performance below expectation
-   Significant train-validation performance gap
-   Feature redundancy or multicollinearity
-   Excessively high model variance

When triggered, the agent will revise preprocessing, feature selection,
or model strategy.

------------------------------------------------------------------------

## 9. Conclusion

Deliverable 1 presents a dataset-agnostic planning agent capable of:

-   Profiling unfamiliar datasets
-   Inferring plausible targets
-   Determining problem type
-   Logging modelling risks
-   Producing structured reasoning artifacts

The system generalizes across datasets without manual supervision and
establishes the foundation for a fully agentic modelling workflow in
subsequent deliverables.
