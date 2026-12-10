"""Tests for tools/protocol.py — the leakage-safe evaluation protocol."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    KFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tools.protocol import (
    LockedHoldout,
    bootstrap_ci,
    choose_cv,
    cross_validate_pipeline,
    split_holdout,
)


def _df(n=200, minority=0.25, seed=0):
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < minority, "neg", "pos")
    x = rng.normal(size=n) + (y == "pos") * 4.0
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "label": y})


# ── split_holdout ─────────────────────────────────────────────────────

def test_split_holdout_is_stratified_and_disjoint():
    df = _df(400)
    res = split_holdout(df, "label", test_size=0.2, seed=1)
    assert res.stratified
    assert len(res.holdout) == 80 and len(res.dev) == 320
    assert set(res.dev.index).isdisjoint(res.holdout.index)
    full = df["label"].value_counts(normalize=True)
    hold = res.holdout["label"].value_counts(normalize=True)
    assert abs(full["neg"] - hold["neg"]) < 0.02


def test_split_holdout_drops_missing_target():
    df = _df(100)
    df.loc[[0, 1, 2], "label"] = np.nan
    res = split_holdout(df, "label", test_size=0.2, seed=0)
    assert res.n_dropped_missing_target == 3
    assert len(res.dev) + len(res.holdout) == 97
    assert res.dev["label"].notna().all() and res.holdout["label"].notna().all()


def test_split_holdout_falls_back_when_class_has_one_member():
    df = _df(50)
    df.loc[0, "label"] = "singleton"
    res = split_holdout(df, "label", test_size=0.2, seed=0)
    assert not res.stratified
    assert len(res.dev) + len(res.holdout) == 50


def test_split_holdout_is_deterministic_for_seed():
    df = _df(150)
    a = split_holdout(df, "label", 0.2, seed=7)
    b = split_holdout(df, "label", 0.2, seed=7)
    assert list(a.holdout.index) == list(b.holdout.index)


# ── choose_cv ─────────────────────────────────────────────────────────

def test_choose_cv_uses_five_stratified_folds_by_default():
    y = pd.Series(["a"] * 60 + ["b"] * 40)
    choice = choose_cv(y, seed=0)
    assert isinstance(choice.splitter, StratifiedKFold)
    assert choice.n_folds == 5


def test_choose_cv_reduces_folds_to_smallest_class():
    y = pd.Series(["a"] * 60 + ["b"] * 3)
    choice = choose_cv(y, seed=0)
    assert isinstance(choice.splitter, StratifiedKFold)
    assert choice.n_folds == 3


def test_choose_cv_uses_three_folds_for_medium_data():
    y = pd.Series(["a"] * 8_000 + ["b"] * 4_000)
    assert choose_cv(y, seed=0).n_folds == 3


def test_choose_cv_uses_single_validation_split_for_large_data():
    y = pd.Series(["a"] * 40_000 + ["b"] * 20_000)
    choice = choose_cv(y, seed=0)
    assert isinstance(choice.splitter, StratifiedShuffleSplit)
    assert choice.n_folds == 1


def test_choose_cv_repeated_for_small_data():
    y = pd.Series(["a"] * 60 + ["b"] * 40)
    choice = choose_cv(y, seed=0, repeated=True)
    assert isinstance(choice.splitter, RepeatedStratifiedKFold)
    assert choice.n_folds == 15


def test_choose_cv_falls_back_to_kfold_for_singleton_class():
    y = pd.Series(["a"] * 30 + ["b"] * 29 + ["c"])
    choice = choose_cv(y, seed=0)
    assert isinstance(choice.splitter, KFold)
    assert "not stratified" in choice.description


# ── cross_validate_pipeline ───────────────────────────────────────────

def test_cross_validate_pipeline_reports_fold_means_and_per_class_f1():
    df = _df(300)
    X, y = df[["x", "noise"]], df["label"]
    cv = choose_cv(y, seed=0)

    def make():
        return Pipeline([("s", StandardScaler()), ("m", LogisticRegression())])

    res = cross_validate_pipeline(make, X, y, cv.splitter)
    for key in ["accuracy", "balanced_accuracy", "f1_macro", "precision_macro",
                "recall_macro", "train_accuracy", "f1_macro_std", "n_folds"]:
        assert key in res
    assert res["n_folds"] == 5
    assert res["balanced_accuracy"] > 0.9
    assert set(res["per_class_f1"]) == {"neg", "pos"}


def test_cross_validate_pipeline_dummy_scores_zero_on_minority():
    df = _df(200)
    X, y = df[["x"]], df["label"]

    def make():
        return DummyClassifier(strategy="most_frequent")

    res = cross_validate_pipeline(make, X, y, choose_cv(y, seed=0).splitter)
    assert res["per_class_f1"]["neg"] == 0.0
    assert res["balanced_accuracy"] == pytest.approx(0.5)


# ── LockedHoldout ─────────────────────────────────────────────────────

def _fitted(df):
    return Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(
        df[["x", "noise"]], df["label"])


def test_locked_holdout_can_be_evaluated_only_once():
    df = _df(300)
    split = split_holdout(df, "label", 0.2, seed=0)
    holdout = LockedHoldout(split.holdout[["x", "noise"]], split.holdout["label"])
    model = _fitted(split.dev)
    holdout.evaluate(model, model_name="LR", seed=0)
    assert holdout.n_evaluations == 1
    with pytest.raises(RuntimeError, match="already been evaluated"):
        holdout.evaluate(model, model_name="LR", seed=0)
    assert holdout.n_evaluations == 1


def test_locked_holdout_reports_metrics_confusion_matrix_and_ci():
    df = _df(400)
    split = split_holdout(df, "label", 0.25, seed=0)
    holdout = LockedHoldout(split.holdout[["x", "noise"]], split.holdout["label"])
    res = holdout.evaluate(_fitted(split.dev), model_name="LR", seed=0, n_boot=300)
    assert res["n"] == 100
    assert res["confusion_matrix"]["labels"] == ["neg", "pos"]
    assert np.array(res["confusion_matrix"]["matrix"]).sum() == 100
    lo, hi = res["ci95"]["f1_macro"]
    assert lo <= res["f1_macro"] <= hi
    assert set(res["per_class"]["neg"]) == {"precision", "recall", "f1", "support"}


# ── bootstrap_ci ──────────────────────────────────────────────────────

def test_bootstrap_ci_is_deterministic_and_ordered():
    rng = np.random.default_rng(0)
    y_true = rng.choice(["a", "b"], 200)
    y_pred = np.where(rng.random(200) < 0.8, y_true, rng.choice(["a", "b"], 200))

    def metric(t, p):
        return f1_score(t, p, average="macro", zero_division=0)

    a = bootstrap_ci(y_true, y_pred, metric, n_boot=200, seed=3)
    b = bootstrap_ci(y_true, y_pred, metric, n_boot=200, seed=3)
    assert a == b
    assert a[0] < a[1]


def test_choose_cv_reports_training_fraction_per_fold():
    small = choose_cv(pd.Series(["a"] * 60 + ["b"] * 40), seed=0)
    large = choose_cv(pd.Series(["a"] * 40_000 + ["b"] * 20_000), seed=0)
    medium = choose_cv(pd.Series(["a"] * 8_000 + ["b"] * 4_000), seed=0)
    assert small.train_fraction == pytest.approx(0.8)
    assert large.train_fraction == pytest.approx(0.8)
    assert medium.train_fraction == pytest.approx(2 / 3)
