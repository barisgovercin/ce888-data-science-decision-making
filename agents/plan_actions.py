"""
Plan actions — the bridge from symbolic plan steps to runtime behaviour.

Every step the planner can emit is registered here as one of:

* a **base** step (always part of the pipeline),
* an **executable** step, which changes :class:`RuntimeConfig` and hence
  what is actually trained, or
* an **advisory** step, which is recorded in the decision trace but does
  not change training.

An unregistered step is a programming error and raises, so the README can
never again describe behaviour that the code does not perform.
"""

from __future__ import annotations

from typing import Any

from tools.runtime_config import RuntimeConfig

HIGH_MISSING_PCT = 40.0
HIGH_CARDINALITY = 50

BASE_STEPS = frozenset({
    "profile_dataset", "build_preprocessor", "select_models",
    "train_models", "evaluate", "reflect", "write_report",
})

EXECUTABLE_STEPS: dict[str, str] = {
    "drop_id_like_columns": "Exclude identifier-like columns from the features.",
    "drop_high_missing_columns": f"Exclude columns with more than {HIGH_MISSING_PCT:.0f}% missing values.",
    "impute_simple_missing": "Median (numeric) / most-frequent (categorical) imputation.",
    "impute_moderate_missing": "Imputation plus binary missing-value indicator features.",
    "reduce_high_cardinality": "Capped one-hot encoding (20 levels, rare levels pooled) for high-cardinality columns.",
    "apply_feature_selection": "Variance filter + ANOVA F-test keeping the top 50% of encoded features.",
    "apply_class_weights": "class_weight='balanced' on every model that supports it.",
    "apply_smote_oversampling": "SMOTE / SMOTENC / SMOTEN inside each training fold (replaces class weights).",
    "use_repeated_cross_validation": "Repeated stratified k-fold CV (3 repeats) for model ranking.",
    "skip_expensive_models": "Leave SVC and KNN out of the candidate pool.",
    "apply_regularisation": "Stronger regularisation in the re-plan model pool.",
    "try_ensemble": "Soft/hard voting ensemble of the top-3 cross-validated models.",
}

ADVISORY_STEPS: dict[str, str] = {
    "add_feature_engineering": "Recommendation only: interaction/polynomial features are not generated automatically.",
}

ADVISORY_PREFIXES = ("prioritize_model:",)
MARKER_PREFIXES = ("replan_attempt_",)


def is_registered(step: str) -> bool:
    return (
        step in BASE_STEPS
        or step in EXECUTABLE_STEPS
        or step in ADVISORY_STEPS
        or step.startswith(ADVISORY_PREFIXES)
        or step.startswith(MARKER_PREFIXES)
    )


def _high_missing_columns(profile: dict[str, Any]) -> list[str]:
    target = profile.get("target")
    return [c for c, pct in profile.get("missing_pct", {}).items()
            if pct > HIGH_MISSING_PCT and c != target]


def plan_to_config(plan: list[str], profile: dict[str, Any]) -> RuntimeConfig:
    """Resolve a plan into the settings the modelling tools execute."""
    unknown = [s for s in plan if not is_registered(s)]
    if unknown:
        raise ValueError(f"Unregistered plan step(s): {unknown}")
    steps = set(plan)

    drop: list[str] = []
    if "drop_id_like_columns" in steps:
        drop.extend(profile.get("id_like_columns", []))
    if "drop_high_missing_columns" in steps:
        drop.extend(_high_missing_columns(profile))
    drop_columns = tuple(dict.fromkeys(drop))

    high_card: tuple[str, ...] = ()
    if "reduce_high_cardinality" in steps:
        n_unique = profile.get("n_unique_by_col", {})
        cats = profile.get("feature_types", {}).get("categorical", [])
        high_card = tuple(c for c in cats
                          if n_unique.get(c, 0) > HIGH_CARDINALITY and c not in drop_columns)

    resampling = "smote" if "apply_smote_oversampling" in steps else None
    class_weight = "balanced" if ("apply_class_weights" in steps and resampling is None) else None

    advisory = tuple(s for s in plan if s in ADVISORY_STEPS or s.startswith(ADVISORY_PREFIXES))

    return RuntimeConfig(
        class_weight=class_weight,
        resampling=resampling,
        drop_columns=drop_columns,
        missing_indicator="impute_moderate_missing" in steps,
        high_cardinality_columns=high_card,
        feature_selection="apply_feature_selection" in steps,
        regularise="apply_regularisation" in steps,
        skip_expensive="skip_expensive_models" in steps,
        try_ensemble="try_ensemble" in steps,
        repeated_cv="use_repeated_cross_validation" in steps,
        advisory=advisory,
    )
