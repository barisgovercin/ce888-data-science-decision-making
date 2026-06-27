"""Tests for agents/reflector.py"""
import pytest

from agents.reflector import reflect, should_replan, apply_replan_strategy


def _profile(**overrides):
    base = {
        "shape": {"rows": 1000, "cols": 10},
        "imbalance_ratio": 1.0,
        "feature_types": {"numeric": [], "categorical": []},
        "missing_pct": {},
        "is_classification": True,
        "notes": [],
    }
    base.update(overrides)
    return base


def _metrics(model, acc=0.8, bal_acc=0.75, f1=0.70, train_acc=None, per_class=None):
    m = {
        "model": model,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_macro": f1,
        "precision_macro": f1,
        "recall_macro": f1,
    }
    if train_acc is not None:
        m["train_accuracy"] = train_acc
    if per_class is not None:
        m["per_class_f1"] = per_class
    return m


# ── baseline comparison ──────────────────────────────────────────────

def test_reflection_detects_weak_signal_vs_baseline():
    """Model barely beating Dummy → issue flagged."""
    dummy = _metrics("DummyMostFrequent", bal_acc=0.50, f1=0.33)
    best = _metrics("RandomForest", bal_acc=0.52, f1=0.40)
    result = reflect(_profile(), evaluation=best, all_metrics=[dummy, best])
    assert any("baseline" in i.lower() or "barely" in i.lower()
               or "marginal" in i.lower() for i in result["issues"])


def test_reflection_accepts_strong_model():
    """Strong model (well above baseline, high F1) → fewer issues."""
    dummy = _metrics("DummyMostFrequent", bal_acc=0.50, f1=0.33)
    best = _metrics("RandomForest", bal_acc=0.88, f1=0.85)
    result = reflect(_profile(), evaluation=best, all_metrics=[dummy, best])
    # Strong models should not recommend replan
    assert result["replan_recommended"] is False


# ── F1 thresholds ────────────────────────────────────────────────────

def test_reflection_flags_critical_low_f1():
    """F1 below acceptable threshold → critical issue."""
    best = _metrics("LR", bal_acc=0.40, f1=0.35)
    result = reflect(_profile(), evaluation=best, all_metrics=[best])
    assert any("critical" in i.lower() for i in result["issues"])
    assert result["replan_recommended"] is True


def test_reflection_flags_modest_f1():
    """F1 between 0.50 and 0.70 → non-critical issue."""
    best = _metrics("LR", bal_acc=0.62, f1=0.62)
    result = reflect(_profile(), evaluation=best, all_metrics=[best])
    assert any("modest" in i.lower() for i in result["issues"])


# ── overfitting detection ────────────────────────────────────────────

def test_reflection_detects_overfitting_from_train_gap():
    """Large train-test gap → overfitting flagged."""
    best = _metrics("RF", acc=0.60, bal_acc=0.58, f1=0.55, train_acc=0.99)
    result = reflect(_profile(), evaluation=best, all_metrics=[best])
    assert any("overfit" in i.lower() for i in result["issues"])


def test_reflection_detects_rf_worse_than_lr():
    """Complex model (RF) worse than simple (LR) → overfitting suspicion."""
    lr = _metrics("LogisticRegression", bal_acc=0.80)
    rf = _metrics("RandomForest", bal_acc=0.70)
    result = reflect(_profile(), evaluation=lr, all_metrics=[lr, rf])
    assert any("underperform" in i.lower() or "noisy" in i.lower() or "simpler" in i.lower()
               for i in result["issues"])


# ── imbalance analysis ──────────────────────────────────────────────

def test_reflection_detects_imbalance_bias():
    """Large gap between accuracy and balanced_accuracy → imbalance bias."""
    best = _metrics("LR", acc=0.90, bal_acc=0.55, f1=0.50)
    profile = _profile(imbalance_ratio=10.0)
    result = reflect(profile, evaluation=best, all_metrics=[best])
    assert any("biased" in i.lower() or "majority" in i.lower() for i in result["issues"])


# ── per-class analysis ───────────────────────────────────────────────

def test_reflection_detects_weak_class():
    """Per-class F1 floor violation should be flagged."""
    best = _metrics("LR", bal_acc=0.70, f1=0.65,
                    per_class={"0": 0.85, "1": 0.20})
    result = reflect(_profile(), evaluation=best, all_metrics=[best])
    assert any("weak" in i.lower() or "per-class" in i.lower() for i in result["issues"])


# ── should_replan ────────────────────────────────────────────────────

def test_should_replan_true_when_recommended():
    assert should_replan({"replan_recommended": True}) is True


def test_should_replan_false_by_default():
    assert should_replan({}) is False


def test_should_replan_false_when_ok():
    assert should_replan({"replan_recommended": False, "status": "ok"}) is False


# ── apply_replan_strategy ────────────────────────────────────────────

def test_apply_replan_returns_modified_plan():
    """apply_replan_strategy should add new steps."""
    original_plan = ["profile_dataset", "train_models", "evaluate"]
    profile = _profile()
    reflection = {
        "issues": ["Macro F1 is modest."],
        "suggestions": ["Try ensemble methods."],
        "replan_reason": "F1 too low",
    }
    new_plan, new_profile = apply_replan_strategy(original_plan, profile, reflection)
    assert len(new_plan) >= len(original_plan)
    assert "_replan_attempt" in new_profile


def test_apply_replan_increments_counter():
    """Multiple replan calls should increment the attempt counter."""
    profile = _profile()
    reflection = {"issues": [], "suggestions": [], "replan_reason": ""}
    _, p1 = apply_replan_strategy(["evaluate"], profile, reflection)
    _, p2 = apply_replan_strategy(["evaluate"], p1, reflection)
    assert p2["_replan_attempt"] == 2
