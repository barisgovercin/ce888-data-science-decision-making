# Offline Agentic Data Scientist

**Module:** CE888 — Data Science and Decision Making  
**Student:** Muhammed Baris Govercin  
**Registration No:** 2501385  
**Academic Year:** 2025/2026  

---

## Overview

This project implements an **Offline Agentic Data Scientist** — an autonomous agent that performs end-to-end classification tasks on unseen datasets without relying on Large Language Models. The agent uses rule-based reasoning, statistical heuristics, and persistent memory to autonomously profile datasets, plan execution strategies, train and evaluate models, reflect on results, and adaptively re-plan when performance is insufficient.

The system is designed around the principle that **agent behaviour matters more than raw accuracy**. Every decision the agent makes is logged with a human-readable reason, creating a full decision trace that can be inspected and audited.

---

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                   run_agent.py                      │
│                  (Entry Point)                      │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│          agentic_data_scientist.py                  │
│              (Orchestrator)                         │
│                                                     │
│  load → profile → plan → train → evaluate → reflect│
│                     ▲                          │    │
│                     └──────── re-plan ◄────────┘    │
└──────┬──────────┬──────────┬────────────────────────┘
       │          │          │
       ▼          ▼          ▼
┌──────────┐ ┌──────────┐ ┌──────────────────────────┐
│ agents/  │ │ tools/   │ │  Persistent Memory       │
│          │ │          │ │  (agent_memory.json)      │
│ planner  │ │ profiler │ │                          │
│ reflector│ │ modelling│ │  • Dataset fingerprints  │
│ memory   │ │ evaluate │ │  • Model win history     │
└──────────┘ └──────────┘ │  • Run history           │
                          └──────────────────────────┘
```

The orchestrator follows a **sense-plan-act-reflect** loop:

1. **Sense**: Load dataset, auto-detect delimiter, detect header presence, normalise missing markers, profile features, infer target
2. **Plan**: Generate a conditional execution plan based on dataset characteristics
3. **Act**: Build preprocessor, select and train models, evaluate performance
4. **Reflect**: Analyse results, detect issues (overfitting, imbalance bias, weak signal)
5. **Re-plan** (if needed): Modify strategy with different models and hyperparameters

---

## How to Run

### Setup

```bash
git clone <repository-url>
cd ce888-agentic-data-scientist
python3 -m venv venv
source venv/bin/activate    # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### Basic Usage

```bash
# Fully autonomous (agent infers the target column)
python run_agent.py --data data/your_dataset.csv --target auto

# Specify target manually
python run_agent.py --data data/your_dataset.csv --target column_name

# With re-planning enabled
python run_agent.py --data data/your_dataset.csv --target auto --max_replans 2
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | required | Path to CSV dataset |
| `--target` | required | Target column name or `auto` |
| `--output_root` | `outputs` | Output directory |
| `--seed` | `42` | Random seed |
| `--test_size` | `0.2` | Test split fraction |
| `--max_replans` | `1` | Maximum re-plan attempts |
| `--quiet` | `False` | Suppress verbose logging |

### Output

Each run creates a timestamped folder in `outputs/` containing:

| File | Description |
|------|-------------|
| `report.md` | Human-readable summary with all results |
| `eda_summary.json` | Dataset profile and characteristics |
| `plan.json` | Execution plan with decision log |
| `metrics.json` | All model metrics |
| `reflection.json` | Agent's self-assessment |
| `decision_trace.json` | Full chronological decision log |
| `confusion_matrix.png` | Best model's confusion matrix |
| `model_comparison.png` | Bar chart comparing all models |
| `feature_importance.png` | Top feature importances (tree models) |

---

## Robust Data Loading

The agent handles real-world CSV quirks automatically:

- **Delimiter detection**: `,`, `;`, `\t`, `|` — detected via `csv.Sniffer`
- **Header detection**: inspects whether the first row matches the data type of subsequent rows; datasets without headers get auto-generated names (`col_0`, `col_1`, …)
- **Non-standard NA markers**: `?`, `NA`, `N/A`, `null`, `unknown`, `-`, and variants
- **Whitespace cleanup**: stripped from both column names and string values
- **Encoding safety**: UTF-8 enforced on Windows terminals

---

## How Planning Works

The planner (`agents/planner.py`) analyses the dataset profile and generates a conditional execution plan. Every decision is recorded with a reason.

### Signals Used for Planning

| Signal | How It Is Measured | Planning Action |
|--------|-------------------|-----------------|
| Dataset size | Row count thresholds | Small: add CV, prefer simple models. Large: skip expensive models (SVC) |
| Class imbalance | max_class / min_class ratio | High (≥3): class_weight='balanced'. Severe (≥10): add SMOTE |
| Missing data | Per-column missing percentage | Low: simple imputation. High (>40%): drop column |
| Feature cardinality | Unique values per categorical | High (>50 unique): flag for encoding strategy |
| Dimensionality | Total column count | High (>80): add feature selection |
| Memory hints | Previous best model for same fingerprint | Prioritise previously successful model |

### Conditional Plan Examples

**Small dataset with no issues:**
```
profile → build_preprocessor → select_models → use_cross_validation → train → evaluate → reflect → report
```

**Large dataset with severe imbalance:**
```
profile → build_preprocessor → select_models → apply_smote → apply_class_weights → train → evaluate → reflect → report
```

**Dataset with high missingness and high cardinality:**
```
profile → drop_high_missing_columns → impute_moderate_missing → reduce_high_cardinality → build_preprocessor → select_models → train → evaluate → reflect → report
```

---

## How Reflection Works

The reflector (`agents/reflector.py`) performs deep analysis after each training cycle:

| Check | What It Detects | Action Triggered |
|-------|----------------|------------------|
| Baseline comparison | Best model barely beats DummyClassifier | Flag weak signal, suggest feature engineering |
| F1 analysis | Macro F1 below acceptable threshold | Recommend replan if critical |
| Overfitting detection | Train accuracy >> test accuracy, or complex model worse than simple | Suggest regularisation |
| Model diversity | All models score within 0.02 of each other | Suggest fundamentally different approaches |
| Imbalance bias | Accuracy >> balanced accuracy gap | Recommend SMOTE or threshold tuning |
| Per-class analysis | Individual class F1 below floor | Targeted oversampling suggestion |

### Re-planning

When reflection identifies critical issues and F1 is below the threshold, the agent re-plans:

1. **Different model pool**: Re-plan iterations use models with different hyperparameters (L1-regularised LR, conservative RF, tuned GB)
2. **Ensemble**: Top-3 models combined into a VotingClassifier
3. **Strategy escalation**: If class_weight alone was insufficient, SMOTE is added
4. **Diminishing returns guard**: Stops after `max_replans` iterations
5. **Adaptive SMOTE**: k_neighbors is adjusted based on minority class size; SMOTE is skipped gracefully when the smallest class has fewer than 2 samples

---

## How Memory Works

The memory system (`agents/memory.py`) provides persistent learning across runs:

- **Dataset fingerprint**: Hash of shape + target + column names, used as a lookup key
- **Run history**: Stores last 20 runs per fingerprint with full metrics
- **Model win tracking**: Counts how many times each model was the best for a fingerprint
- **Planner hints**: On subsequent runs, the planner can prioritise the historically best model

Memory is stored in `agent_memory.json` and persists between sessions.

---

## Target Inference

When `--target auto` is used, the agent infers the target column using a multi-signal scoring system. Every column receives a score based on purely structural and statistical properties — no column names are hardcoded as exclusions.

**Positive signals**: semantic keyword match in column name, binary column (+0.80), low cardinality, integer-coded values, last column position (+0.30), low missingness.

**Negative signals**: high cardinality (ID-like), sequential pattern (auto-increment), long string values (names/descriptions), datetime-parseable, high missingness, constant values, high-precision floats.

The full score breakdown is logged in the decision trace for transparency.

---

## Tested Datasets

The agent was evaluated on ten diverse classification datasets. In every case the target column was inferred correctly without any dataset-specific tuning.

| Dataset | Rows | Cols | Imbalance | Key Challenge | Target | Best Model | F1 |
|---------|------|------|-----------|---------------|--------|------------|-----|
| Example | 20 | 6 | 1.0 | Tiny dataset | label ✓ | LogisticRegression | 1.000 |
| Titanic | 891 | 12 | 1.6 | Missing data, high-cardinality cats | Survived ✓ | LogisticRegression | 0.813 |
| Wine Quality | 1,599 | 12 | 68.1 | Severe multi-class imbalance | quality ✓ | RF_Conservative (replan) | 0.310 → 0.385 |
| Bank Marketing | 45,211 | 17 | 7.5 | Large + imbalance + NA markers | y ✓ | LogisticRegression | 0.718 |
| Adult Income | 32,561 | 15 | 3.2 | No header, `?` as NA | col_14 ✓ | LogisticRegression | 0.771 |
| Mushroom | 8,124 | 23 | 1.1 | All-categorical, no header | col_0 ✓ | KNN | 1.000 |
| Credit Card Fraud | 284,807 | 31 | 577.9 | Extreme imbalance, large | Class ✓ | GB_Tuned (replan) | 0.548 → 0.598 |
| Letter Recognition | 20,000 | 17 | 1.1 | 26-class (A–Z), no header | col_0 ✓ | ExtraTrees | 0.974 |
| Ionosphere | 351 | 35 | 1.8 | Small + high dimensionality | col_34 ✓ | ExtraTrees | 0.984 |
| Dry Bean | 13,611 | 17 | 6.8 | High correlation, 7-class | Class ✓ | SVC_RBF | 0.936 |

---

## Project Structure

```
ce888-agentic-data-scientist/
├── run_agent.py                    # Entry point
├── agentic_data_scientist.py       # Orchestrator (sense-plan-act-reflect loop)
├── requirements.txt                # Dependencies
├── README.md                       # This file
├── conftest.py                     # pytest configuration
├── agent_memory.json               # Persistent memory (auto-generated)
│
├── agents/
│   ├── planner.py                  # Conditional, dataset-aware planning
│   ├── reflector.py                # Deep performance analysis + replan logic
│   └── memory.py                   # JSON-backed persistent memory
│
├── tools/
│   ├── data_profiler.py            # Dataset profiling, target inference
│   ├── modelling.py                # Preprocessing, model selection, training
│   └── evaluation.py               # Metrics, plots, markdown reports
│
├── data/
│   ├── README.md                   # Dataset documentation
│   ├── example_dataset.csv         # Tiny sanity-check dataset (provided)
│   ├── titanic.csv                 # Missing data test
│   ├── winequality-red.csv         # Severe imbalance test
│   ├── bank-full.csv               # Large dataset test
│   ├── adult.csv                   # No-header + NA marker test
│   ├── mushroom.csv                # All-categorical test
│   ├── creditcard.csv              # Extreme imbalance test
│   ├── letter.csv                  # 26-class multi-class test
│   ├── ionosphere.csv              # Small + high-dim test
│   └── drybean.csv                 # High-correlation + 7-class test
│
├── outputs/                        # Run outputs (timestamped subdirectories)
├── report/
│   └── REPORT.pdf                  # Technical report
└── tests/
    ├── test_data_profiler.py       # 15 tests
    ├── test_planner.py             # 14 tests
    ├── test_reflector.py           # 12 tests
    ├── test_memory.py              # 9 tests
    ├── test_modelling.py           # 16 tests
    ├── test_evaluation.py          # 8 tests
    ├── test_smoke_run.py           # 1 end-to-end test
    └── sanity_check.py             # Basic sanity test
```

---

## Testing

```bash
pytest tests/ --cov=agents --cov=tools --cov-report=term-missing
```

Current status: **77 tests, all passing, 86% coverage**.

---

## Dependencies

- Python 3.9+
- pandas, numpy, scikit-learn, matplotlib
- imbalanced-learn (for SMOTE support)
- pytest, pytest-cov (for testing)

All execution is fully offline — no APIs, no cloud services, no LLMs.