"""Tests for tools/modelling.py"""
import os
import tempfile
import shutil

import pandas as pd
import numpy as np
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from tools.modelling import (
    build_preprocessor,
    select_models,
    select_models_replan,
    train_models,
    build_ensemble,
)


# ── fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def simple_df():
    """Small classification dataset for fast tests."""
    np.random.seed(42)
    n = 120
    return pd.DataFrame({
        "num1": np.random.rand(n),
        "num2": np.random.rand(n),
        "cat1": np.random.choice(["a", "b", "c"], n),
        "target": np.random.choice([0, 1], n),
    })


@pytest.fixture
def simple_profile():
    return {
        "shape": {"rows": 120, "cols": 4},
        "feature_types": {
            "numeric": ["num1", "num2"],
            "categorical": ["cat1"],
        },
        "imbalance_ratio": 1.2,
        "notes": [],
    }


@pytest.fixture
def tmp_output_dir():
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


# ── preprocessor ──────────────────────────────────────────────────────

def test_build_preprocessor_returns_column_transformer(simple_profile):
    pre = build_preprocessor(simple_profile)
    assert isinstance(pre, ColumnTransformer)


def test_build_preprocessor_handles_numeric_and_categorical(simple_profile, simple_df):
    pre = build_preprocessor(simple_profile)
    X = simple_df.drop(columns=["target"])
    # Fit and transform — should not raise
    transformed = pre.fit_transform(X)
    assert transformed.shape[0] == len(simple_df)


def test_build_preprocessor_with_only_numeric():
    profile = {
        "shape": {"rows": 50, "cols": 3},
        "feature_types": {"numeric": ["a", "b"], "categorical": []},
    }
    pre = build_preprocessor(profile)
    assert isinstance(pre, ColumnTransformer)


# ── select_models ─────────────────────────────────────────────────────

def test_select_models_includes_dummy(simple_profile):
    """Every candidate list must include the Dummy baseline."""
    candidates = select_models(simple_profile)
    names = [n for n, _ in candidates]
    assert any("Dummy" in n for n in names)


def test_select_models_includes_logistic_regression(simple_profile):
    candidates = select_models(simple_profile)
    names = [n for n, _ in candidates]
    assert any("Logistic" in n for n in names)


def test_select_models_large_dataset_skips_svc():
    """Large dataset should exclude expensive models like SVC."""
    profile = {
        "shape": {"rows": 100000, "cols": 10},
        "feature_types": {"numeric": [], "categorical": []},
        "imbalance_ratio": 1.0,
    }
    candidates = select_models(profile)
    names = [n for n, _ in candidates]
    assert not any("SVC" in n for n in names)


def test_select_models_imbalanced_uses_class_weight(simple_profile):
    """Imbalanced dataset should set class_weight on supported models."""
    simple_profile["imbalance_ratio"] = 5.0
    candidates = select_models(simple_profile)
    # LR should have class_weight="balanced"
    lr = next(m for n, m in candidates if n == "LogisticRegression")
    assert lr.class_weight == "balanced"


# ── select_models_replan ─────────────────────────────────────────────

def test_select_models_replan_differs_from_initial(simple_profile):
    """Replan pool should use different model names than initial."""
    initial_names = {n for n, _ in select_models(simple_profile)}
    replan_names = {n for n, _ in select_models_replan(simple_profile, attempt=1)}
    # Expect at least one new name (tuned variant)
    assert replan_names != initial_names


def test_select_models_replan_has_tuned_variants(simple_profile):
    candidates = select_models_replan(simple_profile, attempt=1)
    names = [n for n, _ in candidates]
    assert any("Conservative" in n or "Tuned" in n or "L1" in n or "Deep" in n
               for n in names)


# ── train_models ──────────────────────────────────────────────────────

def test_train_models_returns_sorted_results(simple_df, simple_profile, tmp_output_dir):
    pre = build_preprocessor(simple_profile)
    candidates = select_models(simple_profile, seed=42)
    payload = train_models(
        df=simple_df, target="target", preprocessor=pre,
        candidates=candidates, seed=42, test_size=0.25,
        output_dir=tmp_output_dir, verbose=False,
    )
    assert "results" in payload
    assert "best" in payload
    assert len(payload["results"]) == len(candidates)

    # Best should be first — verify sorted by balanced_accuracy desc
    scores = [r["metrics"]["balanced_accuracy"] for r in payload["results"]]
    assert scores == sorted(scores, reverse=True)


def test_train_models_best_has_required_metrics(simple_df, simple_profile, tmp_output_dir):
    pre = build_preprocessor(simple_profile)
    candidates = select_models(simple_profile, seed=42)
    payload = train_models(
        df=simple_df, target="target", preprocessor=pre,
        candidates=candidates, seed=42, test_size=0.25,
        output_dir=tmp_output_dir, verbose=False,
    )
    m = payload["best"]["metrics"]
    for key in ["accuracy", "balanced_accuracy", "f1_macro",
                "precision_macro", "recall_macro"]:
        assert key in m


def test_train_models_records_train_accuracy(simple_df, simple_profile, tmp_output_dir):
    """Train accuracy is needed by the reflector for overfitting detection."""
    pre = build_preprocessor(simple_profile)
    candidates = select_models(simple_profile, seed=42)
    payload = train_models(
        df=simple_df, target="target", preprocessor=pre,
        candidates=candidates, seed=42, test_size=0.25,
        output_dir=tmp_output_dir, verbose=False,
    )
    # At least the best model should report train_accuracy
    assert "train_accuracy" in payload["best"]["metrics"]


def test_train_models_records_per_class_f1(simple_df, simple_profile, tmp_output_dir):
    pre = build_preprocessor(simple_profile)
    candidates = select_models(simple_profile, seed=42)
    payload = train_models(
        df=simple_df, target="target", preprocessor=pre,
        candidates=candidates, seed=42, test_size=0.25,
        output_dir=tmp_output_dir, verbose=False,
    )
    assert "per_class_f1" in payload["best"]["metrics"]


def test_train_models_missing_target_raises(simple_df, simple_profile, tmp_output_dir):
    pre = build_preprocessor(simple_profile)
    with pytest.raises(ValueError):
        train_models(
            df=simple_df, target="not_a_column", preprocessor=pre,
            candidates=[], seed=42, test_size=0.25,
            output_dir=tmp_output_dir, verbose=False,
        )


# ── build_ensemble ───────────────────────────────────────────────────

def test_build_ensemble_returns_voting_classifier(simple_df, simple_profile, tmp_output_dir):
    pre = build_preprocessor(simple_profile)
    candidates = select_models(simple_profile, seed=42)
    payload = train_models(
        df=simple_df, target="target", preprocessor=pre,
        candidates=candidates, seed=42, test_size=0.25,
        output_dir=tmp_output_dir, verbose=False,
    )
    result = build_ensemble(payload, top_k=3)
    assert result is not None
    name, estimator = result
    assert "Ensemble" in name


def test_build_ensemble_returns_none_when_too_few_models():
    """Fewer than 2 real candidates → no ensemble possible."""
    payload = {
        "results": [
            {"name": "DummyMostFrequent",
             "pipeline": Pipeline([("model", None)]),
             "metrics": {"balanced_accuracy": 0.5, "f1_macro": 0.3}},
        ]
    }
    assert build_ensemble(payload, top_k=3) is None
