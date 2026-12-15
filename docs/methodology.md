# Methodology: original coursework versus revised version

This note records what changed between the version submitted for CE888 in
April 2026 (commit `9df59d4`) and the revised version (branch
`portfolio-revision`, December 2026), and why.

## 1. Evaluation protocol

| Aspect | Original (April 2026) | Revised (December 2026) |
|---|---|---|
| Data split | One stratified 80/20 split inside `train_models` | Stratified 80/20 split made **first**; the 20 % holdout is wrapped in `LockedHoldout` |
| Dataset profile | Computed on **all rows**, test rows included | Computed on the development rows only |
| Model ranking | Holdout balanced accuracy | Cross-validated balanced accuracy on development data (macro-F1 tie-break) |
| Cross-validation | Computed for small datasets but only reported | Always used for selection: 5-fold (≤10k rows), 3-fold (≤50k), single stratified 80/20 split (>50k); repeated 5×3 for <1,000 rows; never more folds than the smallest class |
| Reflection and re-planning | Driven by holdout metrics | Driven by cross-validated metrics (overfitting = in-fold training accuracy vs. CV accuracy) |
| Ensemble members | Top 3 by holdout score | Top 3 by CV score; the ensemble is itself cross-validated |
| Final model | Best model of the **last** iteration | Best model across **all** iterations by CV score, refitted on all development rows |
| Holdout use | Used for every decision and for the reported number | Scored **once**, after selection; a second evaluation raises an error |
| Uncertainty | None | Percentile bootstrap 95 % CI (1,000 resamples) for holdout macro-F1 and balanced accuracy |
| Memory | Stored holdout metrics; fingerprint used the per-process salted `hash()`, so it never matched across runs | SHA-256 fingerprint; stores the CV-selected model and CV metrics; the hint is advisory |

The only step allowed to see the whole file is target inference. It is a
schema decision based on column structure (cardinality, type, position,
name), and no model is fitted for it.

**How leakage is tested.** `tests/test_leakage.py` runs the agent twice on
the same data. In the second run the holdout is corrupted: labels are
shuffled, a feature is replaced with noise and a categorical column with
an unseen level. The test asserts that the decision trace up to the final
evaluation, the selected model and its CV scores are identical, and that
only the holdout score changes. Further tests check that the holdout is
evaluated exactly once, after the last selection decision, and that the
profile has as many rows as the development set.

## 2. Planner actions

Every step the planner can emit is registered in `agents/plan_actions.py`
as executable or advisory and resolved into a `RuntimeConfig`. An
unregistered step raises an error, and a test enumerates the planner's
outputs over many profiles and reflections.

| Step | Original | Revised |
|---|---|---|
| `drop_high_missing_columns` (>40 % missing) | Symbolic (column kept) | Column excluded |
| ID-like columns ("will be excluded") | Not excluded | `drop_id_like_columns`: unique text columns and dense unique integer indices. Floats are never treated as IDs. |
| `impute_moderate_missing` | Claimed iterative/KNN imputation; used median/mode | Median/most-frequent imputation **plus missing-value indicators** (claim corrected) |
| `reduce_high_cardinality` | Claimed frequency/target encoding; full one-hot used | Capped one-hot (20 levels, rare levels pooled, unseen levels tolerated) |
| `apply_feature_selection` | Symbolic | Variance filter + ANOVA F-test, top 50 %, fitted inside each fold |
| `apply_regularisation` | Symbolic | More conservative re-plan pool (shallower trees, stronger L1, more neighbours) |
| `skip_expensive_models` | Message only; hard-coded size rules | Plan step that removes SVC and KNN (≥15,000 development rows) |
| `use_cross_validation` | Reporting only | Replaced by `use_repeated_cross_validation` for small data (CV is always used) |
| `add_feature_engineering` | Claimed polynomial features | Advisory only (stated as such) |
| `prioritize_model:<name>` | Not used by modelling | Advisory: recorded and compared with the CV winner |

## 3. Preprocessing and class imbalance

* **Dense one-hot encoding.** In the original code Titanic's `Name`,
  `Ticket` and `Cabin` expanded 891 rows into 1,730 dense columns. In the
  revised code, ID-like and mostly-missing columns are dropped and
  high-cardinality columns are capped, so the width is bounded at
  20 columns per high-cardinality feature. Dense output is kept because
  every model in the pool accepts it.
* **SMOTE after one-hot encoding.** The original code interpolated
  one-hot columns, which produced fractional dummy values. It also
  stacked SMOTE on top of `class_weight='balanced'`. The revised default
  is class weighting alone; HistGradientBoosting replaces
  GradientBoosting partly because it supports `class_weight`. SMOTE is
  now a re-planning option, used instead of class weights and applied
  inside each training fold before encoding. The variant follows the
  feature types: SMOTE for numeric data, SMOTENC for mixed data and
  SMOTEN for categorical data. `k_neighbors` is sized for the smallest
  class in a training fold, and when that class is too small the agent
  falls back to class weights and records why. Because selection is by
  CV across iterations, SMOTE is kept only if it scores better.

## 4. Reproducibility

* Exact pins in `requirements.txt` (runtime) and `requirements-dev.txt`
  (tests and lint) for Python 3.12. `pyproject.toml` declares compatible
  ranges and configures pytest, coverage and ruff.
* Every run writes `run_summary.json` with the seed, protocol, CV and
  holdout metrics with CIs, package versions, platform and the dataset's
  SHA-256.
* `scripts/run_experiments.py` runs fresh, memory-free runs over the
  evaluation datasets and writes `results/summary.csv` and `summary.json`.
  With `--seeds 0 1 2 3 4 --results_dir results/multiseed` it repeats the
  protocol on five further splits; `scripts/summarise_seeds.py` turns that
  run into one row per dataset (`results/multiseed/aggregate.csv`).
* `scripts/run_original_protocol.py` re-runs commit `9df59d4` in the
  same pinned environment for a like-for-like comparison.
* Pytest turns `DeprecationWarning` and `FutureWarning` into errors. The
  only exception is a message-scoped one for SciPy deprecations raised
  inside imbalanced-learn.
