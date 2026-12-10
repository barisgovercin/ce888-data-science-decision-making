"""Tests for agents/planner.py"""
import pytest

from agents.planner import create_plan, create_replan


def _base_profile(**overrides):
    """Factory for a minimal dataset profile used in tests."""
    profile = {
        "shape": {"rows": 5000, "cols": 20},
        "feature_types": {"numeric": ["x1", "x2"], "categorical": ["cat1"]},
        "imbalance_ratio": 1.0,
        "missing_pct": {},
        "n_unique_by_col": {"cat1": 3},
        "is_classification": True,
        "notes": [],
    }
    profile.update(overrides)
    return profile


# ── base plan ─────────────────────────────────────────────────────────

def test_base_plan_contains_core_steps():
    """Every plan must contain the core pipeline steps."""
    plan = create_plan(_base_profile())
    for step in ["profile_dataset", "build_preprocessor", "train_models",
                 "evaluate", "reflect", "write_report"]:
        assert step in plan


def test_plan_records_decisions():
    """Planner should populate plan_decisions in the profile."""
    profile = _base_profile()
    create_plan(profile)
    assert "plan_decisions" in profile
    assert len(profile["plan_decisions"]) > 0


# ── imbalance handling ───────────────────────────────────────────────

def test_severe_imbalance_uses_class_weights_not_smote_initially():
    """SMOTE is reserved for re-planning; the first plan uses class weights."""
    plan = create_plan(_base_profile(imbalance_ratio=25.0))
    assert "apply_class_weights" in plan
    assert "apply_smote_oversampling" not in plan


def test_high_imbalance_adds_class_weights_only():
    """Moderate imbalance (3-10) should only add class_weight, not SMOTE."""
    profile = _base_profile(imbalance_ratio=5.0)
    plan = create_plan(profile)
    assert "apply_class_weights" in plan
    assert "apply_smote_oversampling" not in plan


def test_no_imbalance_no_special_steps():
    """Balanced dataset should not add imbalance steps."""
    profile = _base_profile(imbalance_ratio=1.2)
    plan = create_plan(profile)
    assert "apply_smote_oversampling" not in plan
    assert "apply_class_weights" not in plan


# ── size handling ────────────────────────────────────────────────────

def test_small_dataset_uses_repeated_cross_validation():
    """Small dataset (<1000 rows) → repeated CV for more stable ranking."""
    profile = _base_profile(shape={"rows": 500, "cols": 10})
    plan = create_plan(profile)
    assert "use_repeated_cross_validation" in plan


def test_large_dataset_skips_expensive_models_and_repeats():
    """Large datasets skip SVC/KNN and do not repeat CV."""
    profile = _base_profile(shape={"rows": 50000, "cols": 10})
    plan = create_plan(profile)
    assert "skip_expensive_models" in plan
    assert "use_repeated_cross_validation" not in plan


def test_id_like_columns_are_dropped():
    plan = create_plan(_base_profile(id_like_columns=["PassengerId"]))
    assert "drop_id_like_columns" in plan


def test_replan_escalates_to_smote_only_for_imbalanced_data():
    reflection = {"issues": ["Macro F1 is critically low (0.3 < 0.5)."],
                  "suggestions": ["Consider: (2) applying SMOTE if imbalanced."]}
    balanced = create_replan(["train_models"], _base_profile(imbalance_ratio=1.2),
                             reflection, attempt=1)
    imbalanced = create_replan(["train_models"], _base_profile(imbalance_ratio=12.0),
                               reflection, attempt=1)
    assert "apply_smote_oversampling" not in balanced
    assert "apply_smote_oversampling" in imbalanced


# ── missing data ─────────────────────────────────────────────────────

def test_high_missing_triggers_drop():
    """Column with >40% missing should trigger a drop step."""
    profile = _base_profile(missing_pct={"x1": 50.0, "x2": 5.0})
    plan = create_plan(profile)
    assert "drop_high_missing_columns" in plan


def test_moderate_missing_triggers_imputation():
    """20-40% missing → moderate imputation."""
    profile = _base_profile(missing_pct={"x1": 25.0})
    plan = create_plan(profile)
    assert "impute_moderate_missing" in plan


def test_clean_data_no_imputation_steps():
    """No missing data → no imputation steps."""
    profile = _base_profile(missing_pct={"x1": 0.0})
    plan = create_plan(profile)
    assert "drop_high_missing_columns" not in plan
    assert "impute_moderate_missing" not in plan


# ── high cardinality ─────────────────────────────────────────────────

def test_high_cardinality_triggers_reduction():
    """Categorical column with >50 unique values → high-cardinality step."""
    profile = _base_profile(
        feature_types={"numeric": [], "categorical": ["cat_hc"]},
        n_unique_by_col={"cat_hc": 200},
    )
    plan = create_plan(profile)
    assert "reduce_high_cardinality" in plan


# ── memory hints ─────────────────────────────────────────────────────

def test_memory_hint_adds_prioritize_step():
    """Previous best model hint should add a prioritize_model step."""
    hint = {"best_model": "RandomForest"}
    plan = create_plan(_base_profile(), memory_hint=hint)
    assert any("prioritize_model" in s for s in plan)


def test_no_memory_hint_no_prioritize():
    """Without memory hint, no prioritize step should be added."""
    plan = create_plan(_base_profile(), memory_hint=None)
    assert not any("prioritize_model" in s for s in plan)


# ── replan ───────────────────────────────────────────────────────────

def test_replan_adds_ensemble_for_low_f1():
    """Low F1 issues should trigger ensemble in replan."""
    reflection = {
        "issues": ["F1 score is modest (<0.60)."],
        "suggestions": ["Try ensemble methods."],
    }
    original = ["profile_dataset", "train_models", "evaluate"]
    new_plan = create_replan(original, _base_profile(), reflection, attempt=1)
    assert "try_ensemble" in new_plan
    assert any("replan_attempt" in s for s in new_plan)


def test_replan_adds_regularisation_for_overfitting():
    """Overfitting issue should add regularisation step."""
    reflection = {
        "issues": ["Overfitting detected."],
        "suggestions": [],
    }
    original = ["profile_dataset", "train_models", "evaluate"]
    new_plan = create_replan(original, _base_profile(), reflection, attempt=1)
    assert "apply_regularisation" in new_plan
