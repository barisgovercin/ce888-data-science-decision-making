"""
Reflector Agent — Deep performance analysis and adaptive re-planning.

After each training cycle the reflector examines:

  • Best vs baseline improvement  (is the model actually learning?)
  • Overfitting signals            (train vs cross-validated gap)
  • Per-class performance          (which classes struggle?)
  • Model diversity                (are all models the same?)
  • Imbalance-related issues
  • Missing-data impact

Every finding is stored as a structured issue/suggestion pair so the
planner can act on it during re-planning, and the final report can
present it clearly.
"""

from typing import Any, Dict, List, Tuple
import numpy as np

# ── thresholds ────────────────────────────────────────────────────────
MIN_IMPROVEMENT_OVER_BASELINE = 0.05   # balanced accuracy above Dummy
GOOD_F1_THRESHOLD             = 0.70
ACCEPTABLE_F1_THRESHOLD       = 0.50
OVERFIT_GAP_THRESHOLD         = 0.10   # train - test gap
MODEL_SPREAD_THRESHOLD        = 0.02   # if all models within this → low diversity
PER_CLASS_F1_FLOOR            = 0.40   # flag classes below this


# ── analysis helpers ──────────────────────────────────────────────────

def _baseline_comparison(
    best_ba: float,
    all_metrics: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Compare best model against the Dummy baseline."""
    issues, suggestions = [], []

    dummy = next((m for m in all_metrics if "Dummy" in m.get("model", "")), None)
    if dummy is None:
        return issues, suggestions

    dummy_ba = float(dummy.get("balanced_accuracy", 0.0))
    improvement = best_ba - dummy_ba

    if improvement < 0.01:
        issues.append(
            f"Best model barely beats baseline (improvement={improvement:.3f}). "
            "The learned signal may be very weak or absent."
        )
        suggestions.append(
            "Investigate target quality: is the target correctly defined? "
            "Check for data leakage or mislabelled rows."
        )
    elif improvement < MIN_IMPROVEMENT_OVER_BASELINE:
        issues.append(
            f"Improvement over baseline is marginal ({improvement:.3f}). "
            "Pipeline may benefit from better feature engineering."
        )
        suggestions.append(
            "Try adding polynomial or interaction features, "
            "or apply feature selection to remove noise columns."
        )

    return issues, suggestions


def _f1_analysis(f1_macro: float) -> Tuple[List[str], List[str]]:
    """Flag low macro-F1 scores with context-aware suggestions."""
    issues, suggestions = [], []

    if f1_macro < ACCEPTABLE_F1_THRESHOLD:
        issues.append(
            f"Macro F1 is critically low ({f1_macro:.3f} < {ACCEPTABLE_F1_THRESHOLD}). "
            "The model struggles on at least some classes."
        )
        suggestions.append(
            "Consider: (1) increasing model complexity, "
            "(2) applying SMOTE if imbalanced, "
            "(3) verifying that the target column is meaningful."
        )
    elif f1_macro < GOOD_F1_THRESHOLD:
        issues.append(
            f"Macro F1 is modest ({f1_macro:.3f} < {GOOD_F1_THRESHOLD}). "
            "Room for improvement exists."
        )
        suggestions.append(
            "Try hyperparameter tuning (e.g. deeper trees, adjusted C for LR), "
            "or add an ensemble step (VotingClassifier)."
        )

    return issues, suggestions


def _overfitting_check(
    evaluation: Dict[str, Any],
    all_metrics: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """
    Detect overfitting by comparing in-fold training accuracy with
    cross-validated (out-of-fold) accuracy on development data.
    Also flags when complex models don't beat simple ones.
    """
    issues, suggestions = [], []

    train_acc = evaluation.get("train_accuracy")
    val_acc = float(evaluation.get("accuracy", 0.0))

    if train_acc is not None:
        gap = float(train_acc) - val_acc
        if gap > OVERFIT_GAP_THRESHOLD:
            issues.append(
                f"Overfitting detected: train accuracy={train_acc:.3f}, "
                f"cross-validated accuracy={val_acc:.3f} (gap={gap:.3f})."
            )
            suggestions.append(
                "Apply regularisation: reduce max_depth for tree models, "
                "increase C penalty for LR, or add dropout-like strategies "
                "(feature subsampling)."
            )

    # Heuristic: if RandomForest/GB perform similarly to LR, the extra
    # complexity isn't helping — possible noise-fitting
    lr_metric = next((m for m in all_metrics
                      if "Logistic" in m.get("model", "")), None)
    rf_metric = next((m for m in all_metrics
                      if "RandomForest" in m.get("model", "")), None)

    if lr_metric and rf_metric:
        lr_ba = float(lr_metric.get("balanced_accuracy", 0))
        rf_ba = float(rf_metric.get("balanced_accuracy", 0))
        if rf_ba < lr_ba - 0.01:
            issues.append(
                "Complex model (RandomForest) underperforms simpler model "
                f"(LogisticRegression): RF={rf_ba:.3f} vs LR={lr_ba:.3f}. "
                "Possible overfitting or noisy features."
            )
            suggestions.append(
                "Prefer simpler models for this dataset; apply feature "
                "selection to reduce noise."
            )

    return issues, suggestions


def _model_diversity_check(
    all_metrics: List[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """
    Flag when all candidate models produce nearly identical scores,
    suggesting the pipeline hit a ceiling or the task is trivial.
    """
    issues, suggestions = [], []

    # Exclude Dummy from diversity check
    real = [m for m in all_metrics if "Dummy" not in m.get("model", "")]
    if len(real) < 2:
        return issues, suggestions

    scores = [float(m.get("balanced_accuracy", 0)) for m in real]
    spread = max(scores) - min(scores)

    if spread < MODEL_SPREAD_THRESHOLD:
        issues.append(
            f"Low model diversity: all models within {spread:.3f} balanced accuracy. "
            "Pipeline may have hit a performance ceiling."
        )
        suggestions.append(
            "Try fundamentally different approaches: different feature sets, "
            "non-linear kernels, or ensemble methods."
        )

    return issues, suggestions


def _imbalance_analysis(
    dataset_profile: Dict[str, Any],
    evaluation: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Imbalance-specific diagnostics."""
    issues, suggestions = [], []

    imb = float(dataset_profile.get("imbalance_ratio") or 1.0)
    if imb < 3.0:
        return issues, suggestions

    bal_acc = float(evaluation.get("balanced_accuracy", 0))
    acc = float(evaluation.get("accuracy", 0))

    # Large gap between accuracy and balanced accuracy → model biased
    # toward majority class
    gap = acc - bal_acc
    if gap > 0.10:
        issues.append(
            f"Accuracy ({acc:.3f}) is much higher than balanced accuracy "
            f"({bal_acc:.3f}), gap={gap:.3f}. Model is biased toward "
            "the majority class."
        )
        suggestions.append(
            "Imbalance mitigation needed: apply SMOTE oversampling, "
            "adjust class_weight='balanced', or tune the decision threshold."
        )

    return issues, suggestions


def _per_class_analysis(
    evaluation: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """
    Check per-class F1 scores if available.
    Flag classes that fall below the floor.
    """
    issues, suggestions = [], []

    per_class = evaluation.get("per_class_f1")
    if not per_class:
        return issues, suggestions

    weak_classes = [
        cls for cls, f1 in per_class.items()
        if float(f1) < PER_CLASS_F1_FLOOR
    ]

    if weak_classes:
        issues.append(
            f"Weak per-class performance (F1 < {PER_CLASS_F1_FLOOR}) "
            f"for classes: {weak_classes}."
        )
        suggestions.append(
            "Consider: (1) targeted oversampling for weak classes, "
            "(2) error analysis on misclassified samples, "
            "(3) class-specific feature engineering."
        )

    return issues, suggestions


# ── main entry point ──────────────────────────────────────────────────

def reflect(
    dataset_profile: Dict[str, Any],
    evaluation: Dict[str, Any],
    all_metrics: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Perform deep reflection on model training results.

    Parameters
    ----------
    dataset_profile : dict
        Dataset characteristics from the profiler.
    evaluation : dict
        Best model's metrics dictionary.
    all_metrics : list[dict]
        Metrics for every candidate model.

    Returns
    -------
    dict with keys:
        status, best_model, best_score, issues, suggestions,
        replan_recommended, replan_reason
    """
    best_model = evaluation.get("model", "unknown")
    bal_acc = float(evaluation.get("balanced_accuracy", 0.0))
    f1_macro = float(evaluation.get("f1_macro", 0.0))

    all_issues: List[str] = []
    all_suggestions: List[str] = []

    # Run all analysis modules
    for analyser in [
        lambda: _baseline_comparison(bal_acc, all_metrics),
        lambda: _f1_analysis(f1_macro),
        lambda: _overfitting_check(evaluation, all_metrics),
        lambda: _model_diversity_check(all_metrics),
        lambda: _imbalance_analysis(dataset_profile, evaluation),
        lambda: _per_class_analysis(evaluation),
    ]:
        issues, suggestions = analyser()
        all_issues.extend(issues)
        all_suggestions.extend(suggestions)

    # ── replan decision logic ─────────────────────────────────────────
    replan = False
    replan_reason = "No replan needed."

    critical_issues = len([i for i in all_issues
                           if "critically" in i.lower()
                           or "barely" in i.lower()
                           or "overfit" in i.lower()])

    if critical_issues > 0 and f1_macro < GOOD_F1_THRESHOLD:
        replan = True
        replan_reason = (
            f"{critical_issues} critical issue(s) found and "
            f"F1={f1_macro:.3f} is below {GOOD_F1_THRESHOLD}. "
            "Re-planning to try corrective strategies."
        )
    elif f1_macro < ACCEPTABLE_F1_THRESHOLD:
        replan = True
        replan_reason = (
            f"F1={f1_macro:.3f} is below acceptable threshold "
            f"({ACCEPTABLE_F1_THRESHOLD}). Re-planning recommended."
        )

    status = "needs_attention" if all_issues else "ok"

    return {
        "status": status,
        "best_model": best_model,
        "best_score": round(bal_acc, 4),
        "f1_macro": round(f1_macro, 4),
        "issues": all_issues,
        "suggestions": all_suggestions,
        "replan_recommended": replan,
        "replan_reason": replan_reason,
    }


def should_replan(reflection: Dict[str, Any]) -> bool:
    """
    Decide whether to trigger re-planning.

    Uses the reflector's recommendation but also guards against
    infinite loops by checking the replan_recommended flag.
    """
    return bool(reflection.get("replan_recommended", False))


def apply_replan_strategy(
    plan: List[str],
    dataset_profile: Dict[str, Any],
    reflection: Dict[str, Any],
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Modify plan and profile based on reflection findings.

    Delegates to ``planner.create_replan`` for consistency so all
    planning logic lives in one module.
    """
    from agents.planner import create_replan

    # Track which replan attempt this is
    attempt = dataset_profile.get("_replan_attempt", 0) + 1
    dataset_profile["_replan_attempt"] = attempt

    new_plan = create_replan(plan, dataset_profile, reflection, attempt)

    # Log the replan in notes
    notes = list(dataset_profile.get("notes", []))
    notes.append(
        f"Replan #{attempt}: {reflection.get('replan_reason', 'N/A')}"
    )
    dataset_profile["notes"] = notes

    return new_plan, dataset_profile