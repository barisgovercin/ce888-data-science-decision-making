> **Note (December 2026).** This is the technical report submitted for CE888 in
> April 2026, kept unchanged below (apart from removing the author's registration
> number) as a record of the coursework. In that version
> models were ranked, reflected on and reported using the same holdout split, so its
> scores are optimistic; several planner steps it describes were symbolic only, and
> the test/coverage figures refer to that version. See
> [`docs/methodology.md`](../docs/methodology.md) and the main
> [README](../README.md) for the revised protocol and re-run results.

# Offline Agentic Data Scientist — Technical Report

**Student:** Muhammed Baris Govercin  
**Module:** CE888 — Data Science and Decision Making  
**University of Essex — April 2026**

---

## 1. Introduction

### Goal

The goal of this project is to build an autonomous, offline agent that can perform end-to-end classification on any unseen CSV dataset — without human intervention, without cloud APIs, and without Large Language Models.

Given a CSV file the user has never seen before, the agent must:

- Figure out which column is the target (or accept a user hint)
- Understand the dataset's structure, quality, and challenges
- Decide on a preprocessing and modelling strategy
- Train multiple models and pick the best one
- Critically evaluate its own results
- If the results are poor, change strategy and try again
- Produce a complete report with metrics, plots, and a decision trace

### Why Agentic?

A traditional ML pipeline is a fixed sequence: load, clean, train, evaluate, done. It does the same thing regardless of the data. An agentic system is different — it reasons about the data, makes conditional decisions, reflects on outcomes, and adapts.

The assignment brief captures this well: *"Marks are awarded primarily for autonomy, reasoning, planning depth, reflection quality, and system design. Raw predictive accuracy carries low weight."*

This means the value of the system is not in how high the F1 score is, but in whether the agent can explain why it chose a particular strategy, detect when something went wrong, and respond intelligently.

### Scope and Constraints

The system is constrained to:

- Python only (pandas, numpy, scikit-learn, matplotlib, imbalanced-learn)
- Fully offline execution — no APIs, no cloud services, no LLMs
- Classification tasks only (as specified in the assignment)
- Open-source libraries only

---

## 2. System Architecture

### The Sense–Plan–Act–Reflect Loop

The agent follows a four-phase loop, inspired by classical agent architectures:

```
Sense → Plan → Act → Reflect
  ▲                      │
  └──── Re-plan ◄────────┘
```

**Sense.** The agent loads the CSV with automatic delimiter detection, header detection, and non-standard NA marker normalisation. It then profiles the dataset (shape, types, missingness, imbalance, correlations, outliers) and infers the target column.

**Plan.** Based on the profile, the planner generates a conditional execution plan. Each decision is recorded with a human-readable reason. For example: *"Small dataset (<1000 rows). Using stratified k-fold cross-validation to get reliable estimates."*

**Act.** The agent builds a preprocessing pipeline, selects candidate models, trains them, and evaluates on a held-out test set.

**Reflect.** Six diagnostic checks analyse the results: baseline comparison, F1 thresholds, overfitting detection, model diversity, imbalance bias, and per-class performance. If critical issues are found and performance is below threshold, the agent triggers a re-plan.

**Re-plan.** The agent does not simply re-run the same pipeline. It switches to a different model pool with different hyperparameters, optionally adds an ensemble, and escalates imbalance strategies (e.g., from class_weight to SMOTE).

### Module Breakdown

The codebase separates **decision-makers** (agents) from **workers** (tools):

**Orchestrator:**
- `run_agent.py` — command-line entry point
- `agentic_data_scientist.py` — owns the sense–plan–act–reflect loop, coordinates everything

**Agents (decide):**
- `agents/planner.py` — generates conditional plans from dataset profiles
- `agents/reflector.py` — analyses results, recommends re-plans
- `agents/memory.py` — persistent JSON-backed memory across runs

**Tools (act):**
- `tools/data_profiler.py` — dataset profiling and target inference
- `tools/modelling.py` — preprocessing, model selection, training, ensembles
- `tools/evaluation.py` — metrics, confusion matrix, model comparison charts, markdown reports

This separation is deliberate: new tools can be added without touching agent logic, and new decision rules can be swapped in without changing the ML code.

---

## 3. Dataset Understanding

### What Signals Are Extracted

The profiler examines every dataset and extracts the following signals, each of which influences downstream planning:

**Shape and types.** Row count, column count, which columns are numeric vs categorical. This directly drives model selection — small datasets get cross-validation and simpler models; large datasets skip expensive algorithms like SVC.

**Missingness.** Per-column missing percentage. Columns above 40% missing are flagged for dropping. Between 20–40% triggers imputation. Below 20% gets simple median/mode fill. The overall missingness level is also recorded.

**Class imbalance.** The ratio of the largest class to the smallest. This is the most consequential signal: ratios above 3 trigger class_weight='balanced', ratios above 10 trigger SMOTE, and extreme ratios (like Credit Card Fraud's 577:1) stress-test the adaptive SMOTE logic.

**High correlations.** Pairs of numeric columns with Pearson correlation above 0.90 are flagged as potential multicollinearity. On the Dry Bean dataset, the profiler detected Area–ConvexArea at 0.9999 — essentially the same column.

**Outliers.** Numeric columns where more than 5% of values fall outside 1.5×IQR are flagged. This is informational (reported in notes) rather than actionable in the current version.

**ID-like columns.** Columns with a unique ratio above 0.98 are flagged as likely row identifiers and excluded from target inference.

**High-cardinality categoricals.** Categorical columns with more than 50 unique values (e.g., Name, Ticket in Titanic) are flagged for special encoding rather than one-hot.

### Why These Signals Matter

Each signal maps to a real-world data science decision. A human data scientist would look at a dataset and think: "This is imbalanced, I need SMOTE." Or: "This column is 80% missing, I should drop it." The profiler automates this reasoning and makes it explicit.

### Robust Data Loading

Real-world CSVs are messy. The loader handles several common issues automatically:

- **Delimiter detection:** Uses Python's csv.Sniffer to detect commas, semicolons, tabs, or pipes. Wine Quality and Bank Marketing use semicolons — detected correctly.
- **Header detection:** Compares the first row against the rest of the data column-by-column. If the first row's values match the type of subsequent rows, it is treated as data, not a header. Adult and Mushroom datasets have no header — the agent generates col_0, col_1, etc.
- **NA markers:** Recognises ?, NA, N/A, null, unknown, -, and variants. Adult uses ? for missing values; Bank Marketing uses "unknown" for poutcome — both detected correctly.
- **Whitespace cleanup:** Strips leading/trailing spaces from column names and string values.

### Target Inference

When the user specifies `--target auto`, the agent must decide which column is the target. This is one of the hardest design problems because the target could be named anything.

The solution is a multi-signal scoring function. Each column receives a score based on purely structural and statistical properties:

**Positive signals:**
- Semantic keyword match in column name (e.g., "target", "label", "survived", "class"): +1.0
- Binary column (exactly 2 unique values): +0.80
- Low cardinality (≤10 unique): +0.40
- Last column position (strong convention in UCI datasets): +0.30
- Integer-coded with few unique values: +0.15
- Zero missingness: +0.05

**Negative signals:**
- Constant column (1 unique value): -1.0
- Sequential pattern (auto-increment like 1,2,3...): -0.9
- Very high cardinality (>50% unique): -0.8
- Datetime-parseable: -0.8
- Long string values (avg >30 chars): -0.7
- High missingness (>40%): -0.6
- Continuous float with many values: -0.25

No column name is ever hardcoded as an exclusion. Early versions included generic terms like "state" and "type" in the keyword list, but these caused false positives (e.g., "State-gov" in Adult). They were removed in favour of structural signals.

The function correctly identified the target on all 10 evaluation datasets, including header-less datasets (Adult: col_14, Mushroom: col_0, Letter: col_0, Ionosphere: col_34).

---

## 4. Planning Logic

### From Profile to Plan

The planner starts with a minimal base plan and conditionally inserts steps based on the dataset profile. Every insertion is accompanied by a reason string.

The thresholds are gathered at the top of the module for easy auditing:

```
SMALL_ROWS          = 1000
MEDIUM_ROWS         = 15,000
HIGH_IMBALANCE      = 3.0
SEVERE_IMBALANCE    = 10.0
HIGH_MISSING        = 40.0%
HIGH_CARDINALITY    = 50 unique values
HIGH_DIMENSIONALITY = 80 columns
```

### Six Strategy Modules

**1. Missing-data strategy.**
- Column >40% missing → drop (e.g., Cabin in Titanic)
- Column 20–40% missing → iterative/KNN imputation
- Column <20% missing → simple median/mode imputation

**2. Imbalance strategy.**
- Ratio ≥10 → SMOTE + class_weight='balanced' (e.g., Wine Quality, Credit Card)
- Ratio 3–10 → class_weight='balanced' only (e.g., Bank Marketing, Adult)
- Ratio <3 → no intervention

**3. Cardinality strategy.**
- Categorical with >50 unique values → flag for frequency/target encoding (e.g., Name, Ticket in Titanic)

**4. Dimensionality strategy.**
- >80 columns → add feature selection step

**5. Size strategy.**
- <1000 rows → add stratified k-fold CV + prefer simpler models (e.g., Titanic, Ionosphere)
- >15,000 rows → skip expensive models like SVC and KNN (e.g., Bank, Adult, Credit Card, Letter)

**6. Memory strategy.**
- If a previous run exists for the same dataset fingerprint, add a prioritize_model step to bias toward the historically best model

### From Plan to Runtime Flags

The orchestrator translates symbolic plan steps (e.g., "apply_smote_oversampling") into boolean runtime flags (use_smote=True). This keeps the planner purely symbolic and the modelling code unaware of why certain behaviours were requested.

### Different Plans for Different Data

This is the core of the agentic approach. Here are actual plans generated for different datasets:

**Titanic (small, missing, high-cardinality):**
```
profile → drop_high_missing → impute_moderate → reduce_high_cardinality → preprocessor → models → CV → train → evaluate → reflect → report
```

**Bank Marketing (large, imbalanced, NA markers):**
```
profile → drop_high_missing → preprocessor → models → class_weights → train → evaluate → reflect → report
```

**Credit Card Fraud (large, extreme imbalance):**
```
profile → preprocessor → models → SMOTE → class_weights → train → evaluate → reflect → report
```

**Ionosphere (small, high-dim):**
```
profile → preprocessor → models → CV → train → evaluate → reflect → report
```

No two datasets produced the same plan.

---

## 5. Tool Use: Modelling and Evaluation

### Model Pool

The initial model pool contains 8 classifiers:

1. DummyMostFrequent (baseline — essential for comparison)
2. LogisticRegression
3. KNN
4. DecisionTree
5. RandomForest (n_estimators=200–300)
6. ExtraTrees
7. GradientBoosting
8. SVC with RBF kernel

The pool is adapted to the dataset: large datasets skip SVC and KNN; imbalanced datasets set class_weight='balanced' on supported models.

### Replan Model Pool

When the reflector recommends re-planning, a different model pool is used with modified hyperparameters:

- LogisticRegression_L1 (L1 regularisation, C=0.5)
- RandomForest_Conservative (max_depth=6, min_samples_leaf=5, n_estimators=500)
- ExtraTrees_Deep (max_depth=12, n_estimators=400)
- GradientBoosting_Tuned (learning_rate=0.05, subsample=0.8, n_estimators=200)
- KNN_Tuned (n_neighbors=11, weights='distance')

This ensures re-planning explores genuinely different model configurations, not just random seed variations.

### Ensemble

When low performance is detected, a soft-voting VotingClassifier is built from the top-3 models. The ensemble extracts raw model objects (not full pipelines) to avoid double-preprocessing.

### Adaptive SMOTE

SMOTE requires at least k_neighbors+1 samples in the minority class. On extreme imbalance, the default k_neighbors=5 can crash. The agent checks the minority class size before applying SMOTE:
- If min_class ≥ 2: k_neighbors = min(5, min_class - 1)
- If min_class < 2: SMOTE is skipped gracefully, and class_weight is used instead

### Metrics Recorded

For every model, the following are computed:
- Accuracy, balanced accuracy, macro F1, macro precision, macro recall
- Training accuracy (for overfitting detection)
- Per-class F1 scores (for the reflector's per-class analysis)
- Cross-validated balanced accuracy (when CV is enabled)

### Evaluation Outputs

The evaluator produces:
- Confusion matrix (PNG)
- Model comparison bar chart (PNG)
- Feature importance chart (for tree-based models, PNG)
- Classification report (text)
- Human-readable markdown report

---

## 6. Reflection and Re-planning

### Six Diagnostic Checks

After every training cycle, the reflector runs six independent analyses:

**1. Baseline comparison.** If the best model's balanced accuracy is less than 5% above the Dummy baseline, the result is flagged as a weak signal. This catches cases where no model has learned anything meaningful.

**2. F1 thresholds.** Macro F1 below 0.50 is "critical" (model is failing on multiple classes). Between 0.50 and 0.70 is "modest" (room for improvement). Each level triggers different suggestions.

**3. Overfitting detection.** Two indicators: (a) training accuracy more than 10% above test accuracy, and (b) a complex model (RandomForest) performing worse than a simple one (LogisticRegression). The second is a strong signal of noise fitting.

**4. Model diversity.** If all candidate models score within 0.02 balanced accuracy of each other, the pipeline has probably hit a ceiling. This was observed on DryBean where all models scored between 0.920–0.937.

**5. Imbalance bias.** If accuracy is more than 10% higher than balanced accuracy, the model is biased toward the majority class. This is particularly relevant for Credit Card Fraud and Wine Quality.

**6. Per-class performance.** Individual classes with F1 below 0.40 are flagged. On Wine Quality, classes 3 and 4 scored 0.00 F1 due to having only 10 and 53 training samples respectively — correctly flagged.

### When to Re-plan

Re-planning is triggered only when:
- At least one critical issue exists AND macro F1 < 0.70, OR
- Macro F1 < 0.50 regardless of other signals

This prevents wasteful re-runs when performance is already acceptable.

### What Re-planning Changes

A naive re-plan would re-run the same pipeline — useless. Instead, the agent changes strategy:

- **Different model pool** with different hyperparameters
- **Ensemble** of top-3 models (VotingClassifier)
- **Strategy escalation** (class_weight → SMOTE)
- **Regularisation** (if overfitting was detected)

A max_replans guard prevents infinite loops.

### Re-planning in Practice

**Wine Quality:** First run → DecisionTree, F1=0.310. Replan → RF_Conservative, F1=0.385 (+24% relative). The low absolute F1 is expected — with 6 classes where two have fewer than 20 samples, macro F1 is structurally limited.

**Credit Card Fraud:** First run → LR, F1=0.548. Replan → GradientBoosting_Tuned, F1=0.598 (+9% relative). On 577:1 imbalance this is a meaningful improvement.

---

## 7. Memory and Learning

### What Is Stored

After every run, the agent writes to `agent_memory.json`:

- **Dataset fingerprint:** A hash of the shape, target name, and column list. Used as a lookup key.
- **Current record:** The latest best model and its metrics.
- **Full history:** Up to 20 past runs per fingerprint.
- **Model win counts:** How many times each model was the best for this fingerprint.

### How It Is Used

On subsequent runs with the same fingerprint, the planner queries the memory:

1. Retrieves the historically best model name
2. Adds a `prioritize_model:<name>` step to the plan
3. The modelling code can then prioritise that model

This is experience-driven learning, not caching — the full pipeline still runs, but with an informed starting point.

### Limitations of Current Memory

The fingerprint is exact-match: changing a single column name or adding one row produces a different fingerprint. A similarity-based retrieval (comparing profiles by distance) would generalise better across related datasets.

---

## 8. Ethics and Limitations

### Ethical Considerations

The agent does not currently analyse for bias or fairness. On sensitive datasets like Adult (income prediction) and Bank Marketing (loan decisions), a responsible deployment would require:

- Checking whether the model distributes false positives evenly across protected groups (age, gender, race)
- Ensuring that the target column itself is not a proxy for a protected attribute
- Providing model explanations (feature importance is a start, but SHAP values would be stronger)

The system produces feature importance charts and per-class F1 scores, which give some visibility into model behaviour, but a dedicated fairness audit module would be a valuable addition.

### Technical Limitations

**Classification only.** Regression would require different metrics, different preprocessing (no SMOTE), and a different reflector. Adding it is straightforward but was out of scope.

**No hyperparameter search.** Models use fixed configurations. Grid or Bayesian search would improve performance but would also explode runtime and complicate the decision trace.

**Shallow replan heuristics.** Re-plan decisions use keyword matching on issue strings. Statistical significance tests (paired t-tests, Wilcoxon tests on cross-validated scores) would be more principled.

**Exact-match memory.** No similarity search across related datasets.

**No text features.** Text columns are treated as high-cardinality categoricals. NLP features (TF-IDF, embeddings) are out of scope.

**Wine Quality F1.** The low F1 (0.385) on Wine Quality is not a system failure — it is a consequence of extreme minority classes (Quality 3: 10 samples, Quality 8: 18 samples). The agent correctly identifies the problem, applies SMOTE and class_weight, and re-plans. But some problems are intrinsically hard, and the agent's honest reporting of this is a feature, not a bug.

---

## 9. Conclusion and Future Work

### What Was Achieved

This project delivers an offline agentic data scientist that operates end-to-end on unseen classification datasets. The system:

- **Profiles** datasets and extracts 7+ structural signals
- **Infers targets** using a 12-signal scoring function (10/10 datasets correct)
- **Plans conditionally** using 6 strategy modules
- **Trains** 8 candidate models with adaptive preprocessing
- **Reflects** through 6 diagnostic checks
- **Re-plans** with genuinely different strategies when needed
- **Remembers** outcomes across runs via persistent memory
- **Reports** everything with full decision traces

The system was tested on 10 datasets spanning:
- 20 to 284,807 rows (five orders of magnitude)
- 1.0 to 577.9 class imbalance ratio
- 2 to 26 classes
- Datasets with headers, without headers, with non-standard delimiters, with non-standard NA markers, all-categorical features, extreme correlations, and multiple outlier columns

Every target was inferred correctly. Every dataset produced a distinct, dataset-aware plan. The test suite covers 77 tests at 86% line coverage.

### Future Work

- **Hyperparameter optimisation** with a time budget (e.g., 5-minute Bayesian search)
- **Statistical testing** in the reflector (paired t-tests on CV folds)
- **Similarity-based memory** retrieval using profile distance
- **Cost-aware planning** — estimate runtime before committing to expensive models
- **Bias and fairness audit** module for sensitive datasets
- **Self-improvement** — retire consistently losing models, promote winning configurations

---

## Declarations

### Use of AI Tools

AI assistance (Anthropic's Claude) was used during development to support design discussions, generate boilerplate code, and explore implementation alternatives. All generated code was read, understood, tested, and where necessary modified by the author. No code was copied from external solutions or repositories. This disclosure is made in accordance with the module's academic integrity policy.