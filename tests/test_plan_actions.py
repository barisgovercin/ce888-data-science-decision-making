"""Every plan step must be executable or explicitly advisory."""

import itertools

import pytest

from agents.plan_actions import (
    ADVISORY_STEPS,
    BASE_STEPS,
    EXECUTABLE_STEPS,
    is_registered,
    plan_to_config,
)
from agents.planner import create_plan, create_replan


def _profile(rows=5000, cols=20, imbalance=1.0, missing=None, cats=None,
             n_unique=None, id_like=None):
    cats = cats if cats is not None else ["cat1"]
    return {
        "shape": {"rows": rows, "cols": cols},
        "feature_types": {"numeric": ["x1", "x2"], "categorical": cats},
        "imbalance_ratio": imbalance,
        "missing_pct": missing or {},
        "n_unique_by_col": n_unique or {c: 3 for c in cats},
        "id_like_columns": id_like or [],
        "is_classification": True,
        "notes": [],
    }


PROFILES = [
    _profile(rows=300),
    _profile(rows=50_000, imbalance=25.0),
    _profile(imbalance=5.0, missing={"x1": 55.0, "x2": 25.0}),
    _profile(missing={"x1": 8.0}),
    _profile(cats=["hc"], n_unique={"hc": 500}),
    _profile(cols=120),
    _profile(id_like=["row_id"]),
]

REFLECTIONS = [
    {"issues": ["Overfitting detected: train accuracy=1.0"], "suggestions": []},
    {"issues": ["Macro F1 is critically low (0.3 < 0.5)."],
     "suggestions": ["Imbalance mitigation needed: apply SMOTE."]},
    {"issues": ["Improvement over baseline is marginal (0.02)."],
     "suggestions": ["Try adding polynomial or interaction features."]},
]


def test_every_step_the_planner_can_emit_is_registered():
    seen = set()
    for profile, reflection in itertools.product(PROFILES, REFLECTIONS):
        plan = create_plan(dict(profile), memory_hint={"best_model": "RandomForest"})
        replan = create_replan(plan, dict(profile), reflection, attempt=1)
        seen.update(plan)
        seen.update(replan)
    unregistered = [s for s in seen if not is_registered(s)]
    assert not unregistered, f"unregistered plan steps: {unregistered}"


def test_registries_do_not_overlap():
    assert not (set(EXECUTABLE_STEPS) & set(ADVISORY_STEPS))
    assert not (set(EXECUTABLE_STEPS) & BASE_STEPS)


def test_plan_to_config_rejects_unknown_steps():
    with pytest.raises(ValueError, match="no_such_step"):
        plan_to_config(["profile_dataset", "no_such_step"], _profile())


def test_class_weights_are_disabled_when_smote_is_selected():
    plan = ["apply_class_weights", "apply_smote_oversampling"]
    config = plan_to_config(plan, _profile(imbalance=20.0))
    assert config.resampling == "smote"
    assert config.class_weight is None


def test_class_weights_enabled_without_resampling():
    config = plan_to_config(["apply_class_weights"], _profile(imbalance=5.0))
    assert config.class_weight == "balanced"
    assert config.resampling is None


def test_drop_columns_come_from_id_like_and_high_missing_profile_entries():
    profile = _profile(missing={"x1": 55.0, "x2": 10.0}, id_like=["row_id"])
    config = plan_to_config(["drop_id_like_columns", "drop_high_missing_columns"], profile)
    assert set(config.drop_columns) == {"row_id", "x1"}


def test_high_cardinality_columns_exclude_dropped_columns():
    profile = _profile(cats=["hc", "name"], n_unique={"hc": 300, "name": 5000},
                       id_like=["name"])
    config = plan_to_config(["drop_id_like_columns", "reduce_high_cardinality"], profile)
    assert config.high_cardinality_columns == ("hc",)


def test_flags_map_to_config_fields():
    plan = ["impute_moderate_missing", "apply_feature_selection", "apply_regularisation",
            "skip_expensive_models", "try_ensemble", "use_repeated_cross_validation"]
    config = plan_to_config(plan, _profile())
    assert config.missing_indicator and config.feature_selection and config.regularise
    assert config.skip_expensive and config.try_ensemble and config.repeated_cv


def test_advisory_steps_are_recorded_not_executed():
    plan = ["prioritize_model:RandomForest", "add_feature_engineering"]
    config = plan_to_config(plan, _profile())
    assert config.advisory == ("prioritize_model:RandomForest", "add_feature_engineering")
