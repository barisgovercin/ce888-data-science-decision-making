"""Tests for tools/evaluation.py"""
import os
import json
import tempfile
import shutil
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tools.evaluation import (
    save_json,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_feature_importance,
    evaluate_best,
    write_markdown_report,
)


# ── fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def tmp_dir():
    path = tempfile.mkdtemp()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def fake_training_payload():
    """Build a minimal training payload that matches train_models output."""
    np.random.seed(42)
    X = np.random.rand(50, 3)
    y_true = pd.Series(np.random.choice([0, 1], 50))

    # Train a dummy pipeline
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=500)),
    ])
    pipe.fit(X, y_true)
    y_pred = pipe.predict(X)

    best = {
        "name": "LogisticRegression",
        "pipeline": pipe,
        "metrics": {
            "model": "LogisticRegression",
            "accuracy": 0.75,
            "balanced_accuracy": 0.72,
            "f1_macro": 0.70,
            "precision_macro": 0.71,
            "recall_macro": 0.69,
        },
        "X_test": X,
        "y_test": y_true,
        "y_pred": y_pred,
    }
    dummy = {
        "name": "DummyMostFrequent",
        "pipeline": None,
        "metrics": {
            "model": "DummyMostFrequent",
            "accuracy": 0.50, "balanced_accuracy": 0.50,
            "f1_macro": 0.33, "precision_macro": 0.25, "recall_macro": 0.50,
        },
        "X_test": X, "y_test": y_true, "y_pred": y_pred,
    }

    return {
        "results": [best, dummy],
        "best": best,
        "all_metrics": [best["metrics"], dummy["metrics"]],
    }


@dataclass
class FakeCtx:
    run_id: str = "test_run"
    started_at: str = "2026-04-15T12:00:00Z"
    data_path: str = "data/test.csv"
    target: str = "target"
    output_dir: str = "/tmp/test"


# ── save_json ─────────────────────────────────────────────────────────

def test_save_json_writes_valid_file(tmp_dir):
    path = os.path.join(tmp_dir, "out.json")
    save_json(path, {"key": "value", "num": 42})
    assert os.path.exists(path)
    with open(path) as f:
        data = json.load(f)
    assert data["key"] == "value"
    assert data["num"] == 42


def test_save_json_handles_numpy_types(tmp_dir):
    """JSON encoder must handle numpy int/float without crashing."""
    path = os.path.join(tmp_dir, "numpy.json")
    obj = {"count": np.int64(10), "score": np.float64(0.85),
           "array": np.array([1, 2, 3])}
    save_json(path, obj)
    with open(path) as f:
        data = json.load(f)
    assert data["count"] == 10
    assert data["score"] == 0.85
    assert data["array"] == [1, 2, 3]


# ── plots ─────────────────────────────────────────────────────────────

def test_plot_confusion_matrix_creates_image(tmp_dir):
    cm = np.array([[10, 2], [3, 15]])
    path = os.path.join(tmp_dir, "cm.png")
    plot_confusion_matrix(cm, ["0", "1"], path, "Test CM")
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_plot_model_comparison_creates_image(tmp_dir):
    metrics = [
        {"model": "LR", "balanced_accuracy": 0.85},
        {"model": "RF", "balanced_accuracy": 0.80},
        {"model": "Dummy", "balanced_accuracy": 0.50},
    ]
    path = os.path.join(tmp_dir, "cmp.png")
    plot_model_comparison(metrics, path)
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


def test_plot_feature_importance_without_tree_returns_none(tmp_dir, fake_training_payload):
    """Non-tree models have no feature_importances_ — returns None."""
    path = os.path.join(tmp_dir, "fi.png")
    result = plot_feature_importance(fake_training_payload, path)
    # LogisticRegression has no feature_importances_ attribute
    assert result is None


# ── evaluate_best ─────────────────────────────────────────────────────

def test_evaluate_best_produces_all_artefacts(tmp_dir, fake_training_payload):
    result = evaluate_best(fake_training_payload, output_dir=tmp_dir)

    # Expected keys
    assert "best_metrics" in result
    assert "all_metrics" in result
    assert "confusion_matrix_path" in result
    assert "model_comparison_path" in result
    assert "classification_report" in result

    # Files exist
    assert os.path.exists(result["confusion_matrix_path"])
    assert os.path.exists(result["model_comparison_path"])


def test_evaluate_best_classification_report_is_string(tmp_dir, fake_training_payload):
    result = evaluate_best(fake_training_payload, output_dir=tmp_dir)
    assert isinstance(result["classification_report"], str)
    assert len(result["classification_report"]) > 0


# ── write_markdown_report ────────────────────────────────────────────

def test_write_markdown_report_creates_file(tmp_dir, fake_training_payload):
    ctx = FakeCtx(output_dir=tmp_dir)
    eval_payload = evaluate_best(fake_training_payload, output_dir=tmp_dir)

    profile = {
        "shape": {"rows": 50, "cols": 4},
        "feature_types": {"numeric": ["a", "b"], "categorical": []},
        "imbalance_ratio": 1.2,
        "is_classification": True,
        "notes": ["Test note"],
        "plan_decisions": [
            {"step": "test_step", "reason": "test reason"},
        ],
    }
    plan = ["profile_dataset", "train_models", "evaluate"]
    reflection = {
        "status": "ok", "issues": [], "suggestions": [],
        "replan_recommended": False,
    }

    out_path = os.path.join(tmp_dir, "report.md")
    write_markdown_report(
        out_path=out_path, ctx=ctx, fingerprint="fp_test",
        dataset_profile=profile, plan=plan,
        eval_payload=eval_payload, reflection=reflection,
    )

    assert os.path.exists(out_path)
    content = open(out_path).read()
    assert "test_run" in content                         # run_id present
    assert "LogisticRegression" in content               # best model present
    assert "Dataset Profile" in content                  # section header present
