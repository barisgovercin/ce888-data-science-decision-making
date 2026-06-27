"""
Planner Agent — Adaptive, dataset-aware execution planner.

Analyses the dataset profile produced by the data profiler and generates
a conditional, prioritised execution plan.  The planner reasons about:

  • Dataset size  (small / medium / large)
  • Class imbalance severity
  • Missing-data risk
  • Feature cardinality and type mix
  • Memory hints from previous runs on the same fingerprint

Every decision is recorded with a human-readable *reason* so the agent
can explain its own behaviour during the demo.
"""

from typing import Any, Dict, List, Optional, Tuple

# ── thresholds (single place to tune) ─────────────────────────────────
SMALL_ROWS          = 1000
MEDIUM_ROWS         = 15_000
HIGH_IMBALANCE      = 3.0
SEVERE_IMBALANCE    = 10.0
LOW_MISSING_PCT     = 5.0      # percent
MODERATE_MISSING    = 20.0
HIGH_MISSING        = 40.0
HIGH_CARDINALITY    = 50       # unique values in a categorical column
HIGH_DIMENSIONALITY = 80       # total columns before one-hot


# ── helpers ───────────────────────────────────────────────────────────

def _dataset_size_tag(rows: int) -> str:
    """Classify dataset size into small / medium / large."""
    if rows < SMALL_ROWS:
        return "small"
    if rows < MEDIUM_ROWS:
        return "medium"
    return "large"


def _missing_severity(missing_pct: Dict[str, float]) -> Tuple[str, List[str], List[str]]:
    """
    Return (severity_tag, high_missing_cols, moderate_missing_cols).
    missing_pct values are expected as percentages 0-100.
    """
    high = [c for c, v in missing_pct.items() if v > HIGH_MISSING]
    moderate = [c for c, v in missing_pct.items() if MODERATE_MISSING < v <= HIGH_MISSING]

    if high:
        return "high", high, moderate
    if moderate:
        return "moderate", high, moderate
    if any(v > LOW_MISSING_PCT for v in missing_pct.values()):
        return "low", high, moderate
    return "none", high, moderate


def _high_cardinality_cats(profile: Dict[str, Any]) -> List[str]:
    """Return categorical columns with more unique values than threshold."""
    cat_cols = profile.get("feature_types", {}).get("categorical", [])
    n_unique = profile.get("n_unique_by_col", {})
    return [c for c in cat_cols if n_unique.get(c, 0) > HIGH_CARDINALITY]


def _imbalance_tag(ratio: float) -> str:
    if ratio >= SEVERE_IMBALANCE:
        return "severe"
    if ratio >= HIGH_IMBALANCE:
        return "high"
    return "normal"


# ── plan step builders ────────────────────────────────────────────────

def _base_plan() -> List[str]:
    """Minimal pipeline that always runs."""
    return [
        "profile_dataset",
        "build_preprocessor",
        "select_models",
        "train_models",
        "evaluate",
        "reflect",
        "write_report",
    ]


def _add_missing_strategy(plan: List[str], severity: str,
                           high_cols: List[str], decisions: List[Dict]) -> List[str]:
    """Insert missing-data handling steps before preprocessing."""
    idx = plan.index("build_preprocessor")

    if severity == "high":
        # columns above 40 % missing → drop them before modelling
        plan.insert(idx, "drop_high_missing_columns")
        plan.insert(idx + 1, "impute_moderate_missing")
        decisions.append({
            "step": "drop_high_missing_columns",
            "reason": f"Columns with >40 % missing detected: {high_cols}. "
                      "Dropping to avoid noisy imputation.",
        })
    elif severity == "moderate":
        plan.insert(idx, "impute_moderate_missing")
        decisions.append({
            "step": "impute_moderate_missing",
            "reason": "Moderate missingness (20-40 %) detected. "
                      "Applying iterative or KNN imputation.",
        })
    elif severity == "low":
        plan.insert(idx, "impute_simple_missing")
        decisions.append({
            "step": "impute_simple_missing",
            "reason": "Low missingness (<20 %) detected. "
                      "Applying median/mode imputation.",
        })
    return plan


def _add_imbalance_strategy(plan: List[str], tag: str,
                             decisions: List[Dict]) -> List[str]:
    """Insert class-balancing step when imbalance is detected."""
    idx = plan.index("train_models")

    if tag == "severe":
        plan.insert(idx, "apply_smote_oversampling")
        plan.insert(idx + 1, "apply_class_weights")
        decisions.append({
            "step": "apply_smote_oversampling + apply_class_weights",
            "reason": "Severe imbalance (ratio ≥ 10). "
                      "Applying SMOTE and class_weight='balanced' together.",
        })
    elif tag == "high":
        plan.insert(idx, "apply_class_weights")
        decisions.append({
            "step": "apply_class_weights",
            "reason": "High imbalance (ratio ≥ 3). "
                      "Using class_weight='balanced' in supported models.",
        })
    return plan


def _add_cardinality_strategy(plan: List[str], high_card: List[str],
                               decisions: List[Dict]) -> List[str]:
    """Handle high-cardinality categorical features."""
    if not high_card:
        return plan
    idx = plan.index("build_preprocessor")
    plan.insert(idx, "reduce_high_cardinality")
    decisions.append({
        "step": "reduce_high_cardinality",
        "reason": f"High-cardinality categoricals detected: {high_card}. "
                  "Applying frequency/target encoding instead of one-hot.",
    })
    return plan


def _add_dimensionality_strategy(plan: List[str], n_cols: int,
                                  decisions: List[Dict]) -> List[str]:
    """Add feature-selection when column count is high."""
    if n_cols <= HIGH_DIMENSIONALITY:
        return plan
    idx = plan.index("train_models")
    plan.insert(idx, "apply_feature_selection")
    decisions.append({
        "step": "apply_feature_selection",
        "reason": f"High dimensionality ({n_cols} columns). "
                  "Applying variance threshold + mutual-information selection.",
    })
    return plan


def _add_size_strategy(plan: List[str], size_tag: str,
                        decisions: List[Dict]) -> List[str]:
    """Adapt model selection and validation to dataset size."""
    if size_tag == "small":
        idx = plan.index("train_models")
        plan.insert(idx, "use_cross_validation")
        decisions.append({
            "step": "use_cross_validation",
            "reason": "Small dataset (<1 000 rows). Using stratified k-fold "
                      "cross-validation to get reliable estimates.",
        })
        decisions.append({
            "step": "prefer_simple_models",
            "reason": "Small dataset: prioritising simpler models "
                      "(Logistic Regression, small RF) to avoid overfitting.",
        })
    elif size_tag == "large":
        decisions.append({
            "step": "skip_expensive_models",
            "reason": "Large dataset (>15 000 rows): skipping SVC to keep "
                      "runtime manageable. Gradient Boosting preferred.",
        })
    return plan


def _add_memory_hints(plan: List[str], memory_hint: Optional[Dict],
                       decisions: List[Dict]) -> List[str]:
    """Use previous run memory to guide model prioritisation."""
    if not memory_hint:
        return plan

    best_prev = memory_hint.get("best_model")
    if best_prev:
        plan.append(f"prioritize_model:{best_prev}")
        decisions.append({
            "step": f"prioritize_model:{best_prev}",
            "reason": f"Memory recall: '{best_prev}' performed best on a "
                      "previous run with the same dataset fingerprint.",
        })
    return plan


# ── main entry point ──────────────────────────────────────────────────

def create_plan(
    dataset_profile: Dict[str, Any],
    memory_hint: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Generate a conditional, dataset-aware execution plan.

    Parameters
    ----------
    dataset_profile : dict
        Output of ``data_profiler.profile_dataset``.
    memory_hint : dict or None
        Previous run record for the same dataset fingerprint (from memory).

    Returns
    -------
    list[str]
        Ordered list of task names the executor should follow.

    Side-effect: ``dataset_profile["plan_decisions"]`` is populated with
    a list of ``{step, reason}`` dicts explaining every planning choice.
    """
    rows = dataset_profile.get("shape", {}).get("rows", 0)
    cols = dataset_profile.get("shape", {}).get("cols", 0)
    imb = float(dataset_profile.get("imbalance_ratio") or 1.0)
    missing_pct = dataset_profile.get("missing_pct", {})

    # Classify dataset characteristics
    size_tag = _dataset_size_tag(rows)
    imb_tag = _imbalance_tag(imb)
    miss_severity, high_miss, mod_miss = _missing_severity(missing_pct)
    high_card = _high_cardinality_cats(dataset_profile)

    # Start with base plan and a decision log
    plan = _base_plan()
    decisions: List[Dict[str, str]] = []

    decisions.append({
        "step": "initial_assessment",
        "reason": f"Dataset: {rows} rows × {cols} cols | "
                  f"size={size_tag} | imbalance={imb_tag} (ratio={imb:.1f}) | "
                  f"missing={miss_severity} | high_card_cats={len(high_card)}",
    })

    # ── conditional insertions (order matters) ────────────────────────
    plan = _add_missing_strategy(plan, miss_severity, high_miss, decisions)
    plan = _add_cardinality_strategy(plan, high_card, decisions)
    plan = _add_dimensionality_strategy(plan, cols, decisions)
    plan = _add_imbalance_strategy(plan, imb_tag, decisions)
    plan = _add_size_strategy(plan, size_tag, decisions)
    plan = _add_memory_hints(plan, memory_hint, decisions)

    # Store decision log inside the profile so downstream modules can use it
    dataset_profile["plan_decisions"] = decisions

    return plan


# ── replan support ────────────────────────────────────────────────────

def create_replan(
    original_plan: List[str],
    dataset_profile: Dict[str, Any],
    reflection: Dict[str, Any],
    attempt: int,
) -> List[str]:
    """
    Generate a modified plan after a reflection cycle.

    Uses the issues and suggestions from the reflector to insert
    corrective steps into the pipeline.

    Parameters
    ----------
    original_plan : list[str]
        The plan that was just executed.
    dataset_profile : dict
        Current dataset profile (may have been updated).
    reflection : dict
        Output of the reflector (issues, suggestions, etc.).
    attempt : int
        Which replan attempt this is (1-based).

    Returns
    -------
    list[str]
        Updated plan with corrective steps.
    """
    plan = list(original_plan)
    decisions = list(dataset_profile.get("plan_decisions", []))

    issues = reflection.get("issues", [])
    suggestions = reflection.get("suggestions", [])

    # ── Strategy 1: if overfitting detected → add regularisation ──────
    if any("overfit" in s.lower() for s in issues):
        if "apply_regularisation" not in plan:
            idx = plan.index("train_models") if "train_models" in plan else len(plan)
            plan.insert(idx, "apply_regularisation")
            decisions.append({
                "step": "apply_regularisation",
                "reason": f"Replan #{attempt}: overfitting detected. "
                          "Adding regularisation / reducing model complexity.",
            })

    # ── Strategy 2: if low performance → try ensemble / more models ───
    if any("f1" in s.lower() or "weak" in s.lower() or "modest" in s.lower()
           for s in issues):
        if "try_ensemble" not in plan:
            idx = plan.index("evaluate") if "evaluate" in plan else len(plan)
            plan.insert(idx, "try_ensemble")
            decisions.append({
                "step": "try_ensemble",
                "reason": f"Replan #{attempt}: low performance detected. "
                          "Adding VotingClassifier ensemble of top models.",
            })

    # ── Strategy 3: if imbalance mentioned → escalate strategy ────────
    if any("imbalance" in s.lower() for s in suggestions):
        if "apply_smote_oversampling" not in plan:
            idx = plan.index("train_models") if "train_models" in plan else len(plan)
            plan.insert(idx, "apply_smote_oversampling")
            decisions.append({
                "step": "apply_smote_oversampling",
                "reason": f"Replan #{attempt}: imbalance still problematic. "
                          "Escalating to SMOTE oversampling.",
            })

    # ── Strategy 4: if feature engineering suggested ──────────────────
    if any("feature" in s.lower() for s in suggestions):
        if "add_feature_engineering" not in plan:
            idx = plan.index("build_preprocessor") if "build_preprocessor" in plan else 0
            plan.insert(idx + 1, "add_feature_engineering")
            decisions.append({
                "step": "add_feature_engineering",
                "reason": f"Replan #{attempt}: feature engineering recommended. "
                          "Adding polynomial / interaction features.",
            })

    plan.append(f"replan_attempt_{attempt}")
    dataset_profile["plan_decisions"] = decisions

    return plan