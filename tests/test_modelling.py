"""Tests for tools/modelling.py"""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from tools.modelling import (
    build_ensemble,
    build_preprocessor,
    evaluate_candidates,
    make_pipeline_factory,
    select_models,
    select_models_replan,
    smote_k_neighbors,
)
from tools.protocol import choose_cv
from tools.runtime_config import RuntimeConfig

# ── fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def simple_df():
    rng = np.random.default_rng(42)
    n = 160
    y = rng.choice([0, 1], n, p=[0.3, 0.7])
    return pd.DataFrame({
        "num1": rng.normal(size=n) + y * 2.0,
        "num2": rng.random(n),
        "cat1": rng.choice(["a", "b", "c"], n),
        "target": y,
    })


@pytest.fixture
def simple_profile():
    return {
        "shape": {"rows": 160, "cols": 4},
        "feature_types": {"numeric": ["num1", "num2"], "categorical": ["cat1"]},
        "imbalance_ratio": 2.3,
        "notes": [],
    }


def _names(candidates):
    return [n for n, _ in candidates]


# ── preprocessing ─────────────────────────────────────────────────────

def test_preprocessor_drops_configured_columns(simple_df, simple_profile):
    config = RuntimeConfig(drop_columns=("num2",))
    pre = build_preprocessor(simple_profile, config).fit(simple_df.drop(columns="target"))
    names = list(pre.get_feature_names_out())
    assert not any("num2" in n for n in names)
    assert any("num1" in n for n in names)


def test_high_cardinality_columns_are_capped_and_tolerate_unseen_levels():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=500),
                      "hc": [f"level_{i}" for i in rng.integers(0, 100, 500)]})
    profile = {"feature_types": {"numeric": ["x"], "categorical": ["hc"]}}
    pre = build_preprocessor(profile, RuntimeConfig(high_cardinality_columns=("hc",))).fit(X)
    encoded = pre.transform(pd.DataFrame({"x": [0.0], "hc": ["never_seen"]}))
    assert encoded.shape[1] <= 1 + 20
    assert np.isfinite(encoded).all()


def test_low_cardinality_one_hot_ignores_unseen_levels(simple_df, simple_profile):
    pre = build_preprocessor(simple_profile).fit(simple_df.drop(columns="target"))
    out = pre.transform(pd.DataFrame({"num1": [0.0], "num2": [0.5], "cat1": ["zzz"]}))
    assert out.shape[0] == 1


def test_missing_indicator_adds_columns(simple_df, simple_profile):
    X = simple_df.drop(columns="target").copy()
    X.loc[:10, "num1"] = np.nan
    plain = build_preprocessor(simple_profile).fit_transform(X)
    flagged = build_preprocessor(simple_profile, RuntimeConfig(missing_indicator=True)).fit_transform(X)
    assert flagged.shape[1] == plain.shape[1] + 1


def test_feature_selection_keeps_half_of_the_encoded_features(simple_df, simple_profile):
    X, y = simple_df.drop(columns="target"), simple_df["target"]
    plain = build_preprocessor(simple_profile).fit_transform(X, y)
    selected = build_preprocessor(simple_profile, RuntimeConfig(feature_selection=True)).fit_transform(X, y)
    assert 1 <= selected.shape[1] < plain.shape[1]


# ── model pools ───────────────────────────────────────────────────────

def test_select_models_includes_baseline_and_logistic_regression(simple_profile):
    names = _names(select_models(simple_profile))
    assert "DummyMostFrequent" in names and "LogisticRegression" in names


def test_select_models_uses_hist_gradient_boosting(simple_profile):
    candidates = dict(select_models(simple_profile))
    assert isinstance(candidates["HistGradientBoosting"], HistGradientBoostingClassifier)
    assert not any(n == "GradientBoosting" for n in candidates)


def test_skip_expensive_removes_svc_and_knn(simple_profile):
    names = _names(select_models(simple_profile, config=RuntimeConfig(skip_expensive=True)))
    assert not any("SVC" in n or "KNN" in n for n in names)
    assert any("SVC" in n for n in _names(select_models(simple_profile)))


def test_class_weight_comes_from_the_config(simple_profile):
    weighted = dict(select_models(simple_profile, config=RuntimeConfig(class_weight="balanced")))
    for name in ["LogisticRegression", "DecisionTree", "RandomForest", "ExtraTrees",
                 "HistGradientBoosting", "SVC_RBF"]:
        assert weighted[name].class_weight == "balanced", name
    plain = dict(select_models(simple_profile))
    assert plain["LogisticRegression"].class_weight is None


def test_svc_does_not_use_deprecated_probability(simple_profile):
    svc = dict(select_models(simple_profile))["SVC_RBF"]
    assert "probability" not in svc.get_params() or svc.get_params()["probability"] in (False, "deprecated")


def test_replan_pool_differs_and_regularisation_shrinks_models(simple_profile):
    initial = set(_names(select_models(simple_profile)))
    replan = dict(select_models_replan(simple_profile, attempt=1))
    assert set(replan) != initial
    regular = dict(select_models_replan(simple_profile, attempt=1,
                                        config=RuntimeConfig(regularise=True)))
    rf = next(m for n, m in regular.items() if isinstance(m, RandomForestClassifier))
    rf_plain = next(m for n, m in replan.items() if isinstance(m, RandomForestClassifier))
    assert rf.max_depth < rf_plain.max_depth
    lr = next(m for m in regular.values() if isinstance(m, LogisticRegression))
    lr_plain = next(m for m in replan.values() if isinstance(m, LogisticRegression))
    assert lr.alpha > lr_plain.alpha


# ── SMOTE family ──────────────────────────────────────────────────────

def test_smote_k_neighbors_respects_fold_sizes():
    assert smote_k_neighbors(min_class_count=100, train_fraction=0.8) == 5
    assert smote_k_neighbors(min_class_count=3, train_fraction=0.8) == 1
    assert smote_k_neighbors(min_class_count=1, train_fraction=0.8) is None


def _sampler(pipe):
    return next(step for _, step in pipe.steps if hasattr(step, "fit_resample"))


@pytest.mark.parametrize("numeric,categorical,expected", [
    (["num1", "num2"], [], SMOTE),
    (["num1", "num2"], ["cat1"], SMOTENC),
    ([], ["cat1", "cat2"], SMOTEN),
])
def test_smote_variant_matches_feature_types(simple_df, numeric, categorical, expected):
    df = simple_df.assign(cat2=np.where(simple_df["num1"] > 1, "hi", "lo"))
    profile = {"feature_types": {"numeric": numeric, "categorical": categorical}}
    config = RuntimeConfig(resampling="smote")
    factory = make_pipeline_factory(LogisticRegression(max_iter=500), profile, config,
                                    seed=0, smote_k=3)
    pipe = factory()
    assert type(_sampler(pipe)) is expected
    X = df[numeric + categorical]
    pipe.fit(X, df["target"])
    assert len(pipe.predict(X)) == len(X)
    assert factory() is not pipe


# ── candidate evaluation ──────────────────────────────────────────────

def test_evaluate_candidates_sorts_by_cv_score_and_records_failures(simple_df, simple_profile):
    class Broken(LogisticRegression):
        def fit(self, X, y):
            raise RuntimeError("boom")

    X, y = simple_df.drop(columns="target"), simple_df["target"]
    candidates = select_models(simple_profile, seed=0)[:3] + [("Broken", Broken())]
    payload = evaluate_candidates(candidates, X, y, choose_cv(y, seed=0), simple_profile,
                                  RuntimeConfig(), seed=0)
    scores = [r["metrics"]["balanced_accuracy"] for r in payload["results"]]
    assert scores == sorted(scores, reverse=True)
    assert payload["failures"][0]["name"] == "Broken"
    best = payload["results"][0]["metrics"]
    for key in ["balanced_accuracy", "f1_macro", "train_accuracy", "per_class_f1", "model"]:
        assert key in best


def test_evaluate_candidates_drops_smote_when_classes_are_too_small(simple_df, simple_profile):
    X, y = simple_df.drop(columns="target"), simple_df["target"].copy()
    y.iloc[:2] = 2  # a class with two rows: too small for SMOTE inside CV folds
    cv = choose_cv(y, seed=0)
    payload = evaluate_candidates(select_models(simple_profile)[:2], X, y, cv, simple_profile,
                                  RuntimeConfig(resampling="smote"), seed=0)
    assert any("SMOTE skipped" in note for note in payload["notes"])
    assert payload["results"]


# ── ensemble ──────────────────────────────────────────────────────────

def test_build_ensemble_uses_top_real_models(simple_df, simple_profile):
    X, y = simple_df.drop(columns="target"), simple_df["target"]
    payload = evaluate_candidates(select_models(simple_profile, seed=0), X, y,
                                  choose_cv(y, seed=0), simple_profile, RuntimeConfig(), seed=0)
    name, ensemble = build_ensemble(payload, top_k=3)
    assert name.startswith("Ensemble_Top3")
    members = [n for n, _ in ensemble.estimators]
    expected = [r["name"] for r in payload["results"] if "Dummy" not in r["name"]][:3]
    assert members == expected


def test_build_ensemble_returns_none_when_too_few_models():
    payload = {"results": [{"name": "DummyMostFrequent", "estimator": None,
                            "metrics": {"balanced_accuracy": 0.5, "f1_macro": 0.3}}]}
    assert build_ensemble(payload, top_k=3) is None
