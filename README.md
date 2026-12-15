# Offline Agentic Data Scientist

[![tests](https://github.com/barisgovercin/ce888-data-science-decision-making/actions/workflows/tests.yml/badge.svg)](https://github.com/barisgovercin/ce888-data-science-decision-making/actions/workflows/tests.yml)

**Module:** CE888 Data Science and Decision Making, University of Essex (2025/26; submitted April 2026)
**Author:** Muhammed Baris Govercin
**Revised:** December 2026. The evaluation protocol was rebuilt to remove test-set leakage; see [What changed](#what-changed-in-the-december-2026-revision).

The agent runs classification end to end on a CSV file it has not seen before, with no
LLMs and no network access. In turn, it:

1. infers the target column;
2. profiles the data;
3. writes a plan in which each step carries a stated reason;
4. turns the plan into concrete preprocessing and model settings;
5. selects a model by cross-validation;
6. reflects on the results and re-plans if they are weak;
7. reports a final score on a holdout set that it touches exactly once.

Every decision is logged with its reason in `decision_trace.json`.

## How it works

```
CSV ──► load (delimiter, header, NA markers) ──► infer target (column structure only, no model fitted)
                                                     │
                                                     ▼
                          stratified split: development 80 % │ holdout 20 % ──► LockedHoldout (sealed)
                                                     │
                                                     ▼
           profile (development rows only) ──► plan ──► RuntimeConfig ──► cross-validated model selection
                                                ▲                                  │
                                                └──── re-plan ◄── reflect (CV metrics)
                                                                                   │
                               best model across all iterations (CV score), refitted on development rows
                                                                                   │
                                                                                   ▼
                                       LockedHoldout.evaluate() ── once ──► metrics + 95 % bootstrap CI
```

| Component | File | Role |
|---|---|---|
| Orchestrator | `agentic_data_scientist.py` | sense–plan–act–reflect loop; writes all artefacts |
| Evaluation protocol | `tools/protocol.py` | holdout split, CV scheme by data size, `LockedHoldout` (a second evaluation raises), bootstrap CIs |
| Planner | `agents/planner.py` | dataset-aware plan; every step has a reason |
| Plan → settings | `agents/plan_actions.py`, `tools/runtime_config.py` | each plan step is registered as executable or advisory; unknown steps raise |
| Modelling | `tools/modelling.py` | preprocessing, model pools, SMOTE / SMOTENC / SMOTEN inside CV folds, ensembles |
| Reflector | `agents/reflector.py` | overfitting, weak signal, imbalance bias and per-class failure checks on CV metrics |
| Memory | `agents/memory.py` | SHA-256 dataset fingerprint; advisory hint about the previous CV winner |
| Profiler | `tools/data_profiler.py` | column statistics, target inference, ID-like column detection |

### Validation scheme (chosen from the development rows)

| Development rows | Scheme |
|---|---|
| < 1,000 | repeated stratified 5-fold, 3 repeats |
| ≤ 10,000 | stratified 5-fold |
| ≤ 50,000 | stratified 3-fold |
| > 50,000 | one stratified 80/20 split |

The number of folds never exceeds the size of the smallest class. Models are ranked by
cross-validated balanced accuracy, with macro-F1 as the tie-break.

## Quick start

```bash
git clone https://github.com/barisgovercin/ce888-data-science-decision-making.git
cd ce888-data-science-decision-making
python3.12 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # or requirements-dev.txt for tests

python run_agent.py --data data/titanic.csv --target auto --no_memory
```

| Argument | Default | Description |
|---|---|---|
| `--data` | required | path to a CSV file |
| `--target` | required | target column, or `auto` |
| `--output_root` | `outputs` | where the timestamped run folder is written |
| `--seed` | `42` | seed for the split, CV and models |
| `--test_size` | `0.2` | holdout fraction |
| `--max_replans` | `1` | maximum re-planning rounds |
| `--memory_path` | `agent_memory.json` | memory file (ignored by git) |
| `--no_memory` | off | run without reading or writing memory |
| `--quiet` | off | less logging |

Each run folder contains:

- `run_summary.json`: seed, protocol, CV and holdout metrics, package versions and the
  dataset's SHA-256;
- `decision_trace.json`;
- `metrics.json` (CV leaderboard and final holdout);
- `plan.json`, `reflection.json` and `eda_summary.json`;
- `report.md`;
- a confusion matrix, a model comparison and, where available, a feature-importance plot.

## Results

Tables A–C report macro-F1 for seed 42; table D repeats the revised protocol on five more
seeds. The target is always inferred automatically (`--target auto`).
The target column was identified correctly on all ten datasets in both protocols.

### A and B: original protocol (selection and reporting on the same split; optimistic)

| Dataset | **A. Reported in the coursework README (April 2026)**: model | F1 | **B. Independently reproduced** (commit `9df59d4`, pinned environment): model | F1 |
|---|---|---|---|---|
| Example | LogisticRegression | 1.000 | LR | 1.000 |
| Titanic | LogisticRegression | 0.813 | LR | 0.813 |
| Wine Quality (red) | RF_Conservative (re-plan) | 0.310 → 0.385 | Ensemble (top 3, soft) | 0.394 |
| Bank Marketing | LogisticRegression | 0.718 | LR | 0.718 |
| Adult Income | LogisticRegression | 0.771 | LR | 0.771 |
| Mushroom | KNN | 1.000 | KNN | 1.000 |
| Credit Card Fraud | GB_Tuned (re-plan) | 0.548 → 0.598 | GB_Tuned | 0.598 |
| Letter Recognition | ExtraTrees | 0.974 | ExtraTrees | 0.974 |
| Ionosphere | ExtraTrees | 0.984 | ExtraTrees | 0.984 |
| Dry Bean | SVC_RBF | 0.936 | SVC (RBF) | 0.936 |

Column B reruns the submitted code unchanged ([`results/original_protocol/summary.csv`](results/original_protocol/summary.csv)).
It matches the coursework README on nine datasets. On Wine Quality it selects a different final
model, most likely because of library versions; the coursework environment was not recorded. B and
C use the same seed-42 stratified 80/20 split (the same `train_test_split` call), so their holdout
rows are identical.

### C. Revised protocol (holdout sealed before profiling, scored once)

| Dataset | Rows | Holdout rows | Selected by CV | CV macro-F1 (± fold std) | **Holdout macro-F1** (95 % bootstrap CI) | Holdout balanced accuracy |
|---|---|---|---|---|---|---|
| Example | 20 | 4 | LR | 1.000 ± 0.000 | **1.000** (1.000–1.000) | 1.000 |
| Titanic | 891 | 179 | HistGB | 0.814 ± 0.036 | **0.795** (0.729–0.854) | 0.789 |
| Wine Quality (red) | 1,599 | 320 | Ensemble (top 3, soft) (1 re-plan) | 0.360 ± 0.023 | **0.361** (0.316–0.407) | 0.434 |
| Bank Marketing | 45,211 | 9,043 | HistGB | 0.744 ± 0.002 | **0.744** (0.732–0.755) | 0.866 |
| Adult Income | 32,561 | 6,513 | HistGB | 0.795 ± 0.002 | **0.796** (0.785–0.806) | 0.846 |
| Mushroom | 8,124 | 1,625 | RF | 1.000 ± 0.000 | **1.000** (1.000–1.000) | 1.000 |
| Credit Card Fraud | 284,807 | 56,962 | LR (1 re-plan) | 0.550 ± 0.000 | **0.551** (0.540–0.562) | 0.947 |
| Letter Recognition | 20,000 | 4,000 | ExtraTrees | 0.967 ± 0.001 | **0.974** (0.969–0.979) | 0.974 |
| Ionosphere | 351 | 71 | SVC (RBF) | 0.925 ± 0.029 | **0.953** (0.892–1.000) | 0.949 |
| Dry Bean | 13,611 | 2,723 | SVC (RBF) | 0.942 ± 0.003 | **0.936** (0.928–0.945) | 0.937 |

Source: [`results/summary.csv`](results/summary.csv). Per-run decision traces and metrics are in
[`results/runs/`](results/runs). Credit Card Fraud has more than 50,000 development rows, so it
uses a single validation split; its "fold std" is therefore 0.

**Reading the tables**

- A and B are not unbiased estimates. The model with the best holdout score was picked and that
  same score was reported.
- In C the holdout plays no part in any decision, and the scores move in both directions.
  - On Ionosphere, CV picks SVC (holdout 0.953), whereas selecting on the holdout had picked
    ExtraTrees (0.984).
  - On Titanic, the revised preprocessing and CV choose HistGB (0.795) instead of LR (0.813).
  - On Bank Marketing and Adult Income, HistGB, which replaced GradientBoosting, scores higher
    than the original selection.
- Models are ranked by cross-validated **balanced accuracy**, with macro-F1 as the tie-break. On
  Credit Card Fraud (0.17 % fraud) this favours a class-weighted LR, which has high recall but
  many false positives: holdout balanced accuracy 0.947, macro-F1 0.551. A precision–recall-based
  selection metric would suit this dataset better; see [Limitations](#limitations).
- Runtimes are recorded in both CSV files. They are indicative only: the two runs overlapped on
  one Apple M4 Pro laptop. The revised run took about 7 minutes for all ten datasets.

### D. Five further splits (seeds 0–4)

Table C rests on a single split. The revised protocol was rerun with seeds 0–4: each seed draws
its own holdout and CV folds, and every run starts with empty memory.

| Dataset | Holdout macro-F1, mean ± SD over seeds 0–4 | Range | Seed 42 (table C) | Models selected (number of runs) |
|---|---|---|---|---|
| Example | 1.000 ± 0.000 | 1.000–1.000 | 1.000 | LR (5) |
| Titanic | 0.822 ± 0.021 | 0.788–0.842 | 0.795 | SVC (RBF) (3), HistGB (2) |
| Wine Quality (red) | 0.371 ± 0.069 | 0.256–0.427 | 0.361 | Ensemble (3), KNN (1), LR (1); one re-plan in every run |
| Bank Marketing | 0.743 ± 0.004 | 0.736–0.747 | 0.744 | HistGB (5) |
| Adult Income | 0.798 ± 0.005 | 0.793–0.802 | 0.796 | HistGB (5) |
| Mushroom | 1.000 ± 0.000 | 1.000–1.000 | 1.000 | RF (3), KNN (1), decision tree (1) |
| Credit Card Fraud | 0.598 ± 0.067 | 0.554–0.714 | 0.551 | LR (2), RF (1), HistGB (1), Ensemble (1); one re-plan in every run |
| Letter Recognition | 0.970 ± 0.002 | 0.967–0.973 | 0.974 | ExtraTrees (5) |
| Ionosphere | 0.943 ± 0.032 | 0.904–0.984 | 0.953 | SVC (RBF) (3), ExtraTrees (2) |
| Dry Bean | 0.942 ± 0.005 | 0.935–0.947 | 0.936 | SVC (RBF) (5) |

Source: [`results/multiseed/aggregate.csv`](results/multiseed/aggregate.csv), built by
`scripts/summarise_seeds.py` from the per-run rows in
[`results/multiseed/summary.csv`](results/multiseed/summary.csv). SD is the sample standard
deviation over the five seeds.

- The target column was identified correctly in all 50 runs.
- On the four largest multi-fold datasets (Bank Marketing, Adult Income, Letter Recognition,
  Dry Bean) the five scores span at most 0.013, and the seed-42 score is within 0.006 of
  their mean.
- On small or extremely imbalanced data the split matters as much as the method. Wine Quality
  ranges from 0.256 to 0.427, Ionosphere from 0.904 to 0.984 and Credit Card Fraud from 0.554
  to 0.714. Credit Card Fraud's seed-42 score (0.551) is below all five; Titanic's (0.795) is
  below four of the five. Differences of this size between single-split results say little
  about the methods.
- The selected model is stable on the larger datasets. On the smaller ones it changes with the
  split, because several models score within CV noise of each other.
- The run took about 43 minutes on the same laptop, 34 of them on Credit Card Fraud. Other work
  was running at the same time, so treat the recorded runtimes as indicative.

## Reproducing

```bash
pip install -r requirements-dev.txt
python scripts/fetch_creditcard.py            # ~150 MB; verified by SHA-256 (not stored in git)
python scripts/run_experiments.py --seeds 42  # revised protocol, all ten datasets -> results/
python scripts/run_experiments.py --seeds 0 1 2 3 4 --results_dir results/multiseed \
    --work_dir outputs/experiments_multiseed     # table D (about 45 minutes)
python scripts/summarise_seeds.py --results_dir results/multiseed  # -> aggregate.csv
pytest --cov                                  # tests and coverage
ruff check .
```

`scripts/run_original_protocol.py --original_root <checkout of 9df59d4>` reruns the April
2026 code in the same environment. It writes `results/original_protocol/summary.csv`.

## Tests

```bash
pytest --cov      # 118 passed; 93 % line coverage of agents/, tools/ and agentic_data_scientist.py
ruff check .      # all checks passed
```

The submitted version had 77 tests with 86 % coverage, and that coverage measured only `agents/`
and `tools/`. The tests include `tests/test_leakage.py`, which checks that the holdout cannot
influence any decision and is evaluated exactly once. Warnings about deprecated library APIs fail
the test run. CI runs the same checks on GitHub Actions (Ubuntu, Python 3.12).

## Limitations

- **Few splits.** Table C is one holdout split (seed 42), and table D adds five more. On
  small datasets (Ionosphere has a 71-row holdout, the example dataset 4 rows) and on Credit
  Card Fraud, scores move by several points between splits, so small differences between
  models or runs are not meaningful.
- **Heuristic target inference.** Target inference uses the whole file. It reads only column
  structure and fits no model, but it can still pick the wrong column on unusual schemas.
  Passing `--target` explicitly avoids this.
- **Fixed rules.** The planner's rules and thresholds were hand-designed on the development
  datasets listed below. They are not learned, and on very different data they may not
  generalise.
- **No hyper-parameter search.** Model pools are small and fixed: the first round uses
  defaults, and re-plans try conservative variants.
- **Large data gets cheaper validation.** From 15,000 development rows the agent skips SVC
  and KNN. Above 50,000 rows it also validates on a single split instead of k-fold CV. Both
  trade selection accuracy for runtime.
- **Advisory memory.** Memory hints are advisory and are checked against the CV winner. They
  never override the CV decision.
- **Dense encoding.** Capped one-hot output is dense. Very wide categorical data could still
  need sparse encoding.
- **Selection metric for extreme imbalance.** Balanced accuracy is the selection metric for every
  dataset. With extreme imbalance (Credit Card Fraud), it rewards recall at the cost of precision.
  Choosing an average-precision or F1-based criterion from the imbalance profile would be a natural
  next step. Any such change should be validated on new data, not on the holdout reported here.

## Data

The evaluation datasets are public (Kaggle and the UCI Machine Learning Repository); sources
and licences are listed in [`data/README.md`](data/README.md). The credit card file is too
large for git, so `scripts/fetch_creditcard.py` downloads it and checks its checksum. Some
datasets (for example Adult Income and Bank Marketing) contain sensitive attributes such as
age, sex and marital status. The agent optimises predictive scores only and does not check
fairness, so its models should not be used for decisions about people without a separate
fairness and impact assessment.

## What changed in the December 2026 revision

The full item-by-item comparison is in [`docs/methodology.md`](docs/methodology.md). The
main changes:

- **Evaluation leakage removed.** The original code profiled all rows and ranked models on
  the test split. It also reflected on test metrics and re-planned from them. The holdout is
  now split off first, sealed, and scored once after every decision has been made.
  `tests/test_leakage.py` corrupts the holdout and checks that no decision changes.
- **Planner flags are real.** Every plan step now changes what runs: feature selection,
  regularisation, ID and missing-column dropping, capped one-hot encoding, repeated CV and
  skipping expensive models. Steps that remain advisory are labelled as such.
- **Preprocessing fixed.** SMOTE is no longer applied to one-hot columns or stacked on class
  weights: SMOTE, SMOTENC or SMOTEN runs inside CV folds before encoding, as a re-planning
  option. High-cardinality columns no longer explode into thousands of dense dummies.
- **Portability and reproducibility.** Dependencies are pinned. The memory fingerprint is now
  stable across processes; it previously used Python's salted `hash()`. Deprecated
  `datetime.utcnow`, `SVC(probability=True)` and `LogisticRegression(C=...)` usage was
  removed, as were pandas 3 string-dtype bugs in the profiler. Every run writes a
  machine-readable summary.
- **Original work preserved.** The coursework report is in [`report/`](report), the EDA
  notebook in [`eda/`](eda) and the demo in [`demo/`](demo). Their figures describe the
  April 2026 protocol.
