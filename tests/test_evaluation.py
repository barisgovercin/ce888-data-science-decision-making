"""Tests for tools/evaluation.py"""

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from tools.evaluation import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    save_json,
    write_final_artefacts,
    write_markdown_report,
)
from tools.modelling import make_pipeline_factory
from tools.protocol import LockedHoldout


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 120
    y = pd.Series(rng.choice(["no", "yes"], n))
    X = pd.DataFrame({"a": rng.normal(size=n) + (y == "yes") * 2, "b": rng.normal(size=n),
                      "c": rng.choice(["u", "v"], n)})
    profile = {"feature_types": {"numeric": ["a", "b"], "categorical": ["c"]}}
    return X, y, profile


def _fit(model, data):
    X, y, profile = data
    return make_pipeline_factory(model, profile)().fit(X, y)


LEADERBOARD = [
    {"model": "RandomForest", "balanced_accuracy": 0.81, "balanced_accuracy_std": 0.03,
     "f1_macro": 0.80, "accuracy": 0.82, "iteration": 1},
    {"model": "DummyMostFrequent", "balanced_accuracy": 0.50, "balanced_accuracy_std": 0.0,
     "f1_macro": 0.33, "accuracy": 0.55, "iteration": 1},
]


@dataclass
class FakeCtx:
    run_id: str = "test_run"
    started_at: str = "2026-12-10T12:00:00Z"
    data_path: str = "data/test.csv"
    target: str = "label"
    output_dir: str = "/tmp/test"
    seed: int = 42


def test_save_json_handles_numpy_types(tmp_path):
    path = tmp_path / "x.json"
    save_json(str(path), {"i": np.int64(3), "f": np.float32(0.5), "a": np.arange(2)})
    assert json.loads(path.read_text()) == {"i": 3, "f": 0.5, "a": [0, 1]}


def test_plot_confusion_matrix_creates_image(tmp_path):
    path = tmp_path / "cm.png"
    plot_confusion_matrix(np.array([[5, 1], [2, 7]]), ["a", "b"], str(path), "CM")
    assert path.exists()


def test_plot_model_comparison_labels_cross_validation(tmp_path):
    path = tmp_path / "cmp.png"
    plot_model_comparison(LEADERBOARD, str(path))
    assert path.exists()


def test_feature_importance_for_tree_model(tmp_path, data):
    path = tmp_path / "fi.png"
    pipe = _fit(RandomForestClassifier(n_estimators=10, random_state=0), data)
    assert plot_feature_importance(pipe, "RandomForest", str(path)) == str(path)
    assert path.exists()


def test_feature_importance_returns_none_for_linear_model(tmp_path, data):
    pipe = _fit(LogisticRegression(), data)
    assert plot_feature_importance(pipe, "LR", str(tmp_path / "fi.png")) is None


def test_write_final_artefacts_uses_the_holdout_result(tmp_path, data):
    X, y, _ = data
    pipe = _fit(RandomForestClassifier(n_estimators=10, random_state=0), data)
    final = LockedHoldout(X, y).evaluate(pipe, model_name="RandomForest", n_boot=50)
    paths = write_final_artefacts(final, LEADERBOARD, pipe, str(tmp_path))
    assert os.path.exists(paths["confusion_matrix"])
    assert os.path.exists(paths["model_comparison"])
    assert paths["feature_importance"] is not None


def test_markdown_report_separates_selection_from_holdout(tmp_path, data):
    X, y, _ = data
    pipe = _fit(LogisticRegression(), data)
    final = LockedHoldout(X, y).evaluate(pipe, model_name="LogisticRegression", n_boot=50)
    profile = {"shape": {"rows": 96, "cols": 4},
               "feature_types": {"numeric": ["a", "b"], "categorical": ["c"]},
               "imbalance_ratio": 1.1, "is_classification": True, "notes": ["n1"],
               "plan_decisions": [{"step": "s", "reason": "r"}]}
    out = tmp_path / "report.md"
    write_markdown_report(
        out_path=str(out), ctx=FakeCtx(), fingerprint="fp_x", dataset_profile=profile,
        plan=["profile_dataset", "train_models"], leaderboard=LEADERBOARD,
        selected={"model": "LogisticRegression", "iteration": 1, **LEADERBOARD[0]},
        final=final, reflection={"status": "ok", "issues": [], "suggestions": [],
                                 "replan_recommended": False},
        protocol={"n_dev": 96, "n_holdout": 24, "validation_scheme": "stratified 5-fold CV",
                  "stratified_split": True},
    )
    text = out.read_text()
    assert "Model selection (cross-validation on development data)" in text
    assert "Final holdout evaluation (used once)" in text
    assert "95% CI" in text
    assert "test_run" in text
