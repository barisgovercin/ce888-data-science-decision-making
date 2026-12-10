"""
Modelling tools — preprocessing, candidate pools, resampling-aware
pipelines, cross-validated candidate evaluation and ensembles.

All behaviour is driven by a :class:`RuntimeConfig` resolved from the plan,
so every planner decision that claims to change training actually does.

Design choices (see docs/methodology.md):

* One-hot encoding is dense but bounded: identifier-like and mostly-missing
  columns are dropped by the plan, and high-cardinality columns are capped at
  20 levels with rare levels pooled.
* Imbalance is handled with ``class_weight='balanced'`` by default.  The
  SMOTE family is a re-planning option only, chosen by feature types
  (SMOTE for numeric, SMOTENC for mixed, SMOTEN for categorical data) and
  applied *before* one-hot encoding so no fractional dummy values are made.
  It replaces class weights rather than being stacked on them.
* Candidates are compared by cross-validation on development data only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from tools.protocol import CVChoice, cross_validate_pipeline
from tools.runtime_config import RuntimeConfig

HIGH_CARD_MAX_CATEGORIES = 20
SELECT_PERCENTILE = 50
MAX_SMOTE_NEIGHBOURS = 5
DEFAULT_CONFIG = RuntimeConfig()

Candidate = tuple[str, Any]


# ── preprocessing ─────────────────────────────────────────────────────

def _feature_columns(profile: dict[str, Any], config: RuntimeConfig) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric, low-cardinality categorical, high-cardinality categorical)."""
    drop = set(config.drop_columns)
    high_set = set(config.high_cardinality_columns)
    num = [c for c in profile["feature_types"]["numeric"] if c not in drop]
    cat = [c for c in profile["feature_types"]["categorical"] if c not in drop]
    return num, [c for c in cat if c not in high_set], [c for c in cat if c in high_set]


def _one_hot(high_cardinality: bool) -> OneHotEncoder:
    if high_cardinality:
        return OneHotEncoder(handle_unknown="infrequent_if_exist",
                             max_categories=HIGH_CARD_MAX_CATEGORIES, sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _encoder(num: list[str], low: list[str], high: list[str],
             impute: bool, indicator: bool) -> ColumnTransformer:
    def branch(kind: str) -> Pipeline:
        steps: list[tuple[str, Any]] = []
        if impute:
            strategy = "median" if kind == "num" else "most_frequent"
            steps.append(("imputer", SimpleImputer(strategy=strategy, add_indicator=indicator)))
        steps.append(("scaler", StandardScaler()) if kind == "num"
                     else ("onehot", _one_hot(kind == "high")))
        return Pipeline(steps)

    transformers = [(name, branch(kind), cols)
                    for name, kind, cols in (("num", "num", num), ("cat", "low", low),
                                             ("cat_hc", "high", high)) if cols]
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _selection_steps() -> list[tuple[str, Any]]:
    return [("variance", VarianceThreshold()),
            ("select", SelectPercentile(f_classif, percentile=SELECT_PERCENTILE))]


def build_preprocessor(profile: dict[str, Any], config: RuntimeConfig | None = None):
    """Imputation, scaling and (bounded) one-hot encoding, plus optional feature selection."""
    config = config or DEFAULT_CONFIG
    num, low, high = _feature_columns(profile, config)
    encoder = _encoder(num, low, high, impute=True, indicator=config.missing_indicator)
    if not config.feature_selection:
        return encoder
    return Pipeline([("encode", encoder), *_selection_steps()])


# ── candidate pools ───────────────────────────────────────────────────

def select_models(
    profile: dict[str, Any],
    seed: int = 42,
    config: RuntimeConfig | None = None,
) -> list[Candidate]:
    """Initial candidate pool, adapted to the dataset and the plan."""
    config = config or DEFAULT_CONFIG
    rows = profile["shape"]["rows"]
    cols = profile["shape"]["cols"]
    cw = config.class_weight
    n_trees = 200 if rows < 5000 else 300

    candidates: list[Candidate] = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed)),
    ]
    if not config.skip_expensive:
        candidates.append(("KNN", KNeighborsClassifier(n_neighbors=min(7, max(3, rows // 50)))))
    candidates += [
        ("DecisionTree", DecisionTreeClassifier(max_depth=min(10, max(3, cols // 2)),
                                                class_weight=cw, random_state=seed)),
        ("RandomForest", RandomForestClassifier(n_estimators=n_trees, random_state=seed,
                                                n_jobs=-1, class_weight=cw)),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=n_trees, random_state=seed,
                                            n_jobs=-1, class_weight=cw)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, early_stopping=False, class_weight=cw, random_state=seed)),
    ]
    if not config.skip_expensive:
        candidates.append(("SVC_RBF", SVC(kernel="rbf", class_weight=cw, random_state=seed)))
    return candidates


def select_models_replan(
    profile: dict[str, Any],
    seed: int = 42,
    attempt: int = 1,
    config: RuntimeConfig | None = None,
) -> list[Candidate]:
    """Alternative pool for re-planning; ``config.regularise`` makes it more conservative."""
    config = config or DEFAULT_CONFIG
    cw = config.class_weight
    reg = config.regularise
    s = seed + attempt
    tag = "_Reg" if reg else ""

    candidates: list[Candidate] = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        (f"LogisticRegression_L1{tag}", LogisticRegression(
            solver="saga", max_iter=3000, alpha=10.0 if reg else 2.0, l1_ratio=1.0,
            class_weight=cw, random_state=s)),
        (f"RandomForest_Conservative{tag}", RandomForestClassifier(
            n_estimators=500, max_depth=4 if reg else 6, min_samples_leaf=10 if reg else 5,
            random_state=s, n_jobs=-1, class_weight=cw)),
        ("ExtraTrees_Shallow_Reg" if reg else "ExtraTrees_Deep", ExtraTreesClassifier(
            n_estimators=400, max_depth=6 if reg else 12, random_state=s, n_jobs=-1,
            class_weight=cw)),
        (f"HistGradientBoosting_Tuned{tag}", HistGradientBoostingClassifier(
            max_iter=200, max_depth=2 if reg else 3, learning_rate=0.05,
            l2_regularization=1.0 if reg else 0.0, early_stopping=False,
            class_weight=cw, random_state=s)),
    ]
    if not config.skip_expensive:
        candidates.append((f"KNN_Tuned{tag}", KNeighborsClassifier(
            n_neighbors=21 if reg else 11, weights="distance")))
    return candidates


# ── pipelines (with optional SMOTE family) ────────────────────────────

def smote_k_neighbors(min_class_count: int, train_fraction: float) -> int | None:
    """Neighbours SMOTE can use when every fit sees ``train_fraction`` of the rows."""
    smallest_in_fit = math.floor(min_class_count * train_fraction)
    k = min(MAX_SMOTE_NEIGHBOURS, smallest_in_fit - 1)
    return k if k >= 1 else None


def make_pipeline_factory(
    model: Any,
    profile: dict[str, Any],
    config: RuntimeConfig | None = None,
    seed: int = 42,
    smote_k: int | None = None,
) -> Callable[[], Pipeline]:
    """Return a function that builds a fresh, unfitted pipeline for *model*."""
    config = config or DEFAULT_CONFIG
    resample = config.resampling == "smote" and not isinstance(model, DummyClassifier)
    if resample and smote_k is None:
        raise ValueError("smote_k is required when resampling is enabled")

    if not resample:
        return lambda: Pipeline([("preprocess", build_preprocessor(profile, config)),
                                 ("model", clone(model))])

    num, low, high = _feature_columns(profile, config)
    cat = low + high
    if not cat:
        # Numeric only: SMOTE after imputation/scaling.  Missing-value
        # indicators are switched off so no binary column is interpolated.
        plain = replace(config, missing_indicator=False)
        return lambda: ImbPipeline([
            ("preprocess", build_preprocessor(profile, plain)),
            ("smote", SMOTE(k_neighbors=smote_k, random_state=seed)),
            ("model", clone(model)),
        ])

    def factory() -> ImbPipeline:
        imputers = [(n, SimpleImputer(strategy=st), cols)
                    for n, st, cols in (("num", "median", num), ("cat", "most_frequent", cat)) if cols]
        impute = ColumnTransformer(imputers, remainder="drop",
                                   verbose_feature_names_out=False).set_output(transform="pandas")
        sampler = (SMOTENC(categorical_features=cat, k_neighbors=smote_k, random_state=seed)
                   if num else SMOTEN(k_neighbors=smote_k, random_state=seed))
        steps: list[tuple[str, Any]] = [
            ("impute", impute),
            ("smote", sampler),
            ("preprocess", _encoder(num, low, high, impute=False, indicator=False)),
        ]
        if config.feature_selection:
            steps += _selection_steps()
        steps.append(("model", clone(model)))
        return ImbPipeline(steps)

    return factory


# ── cross-validated evaluation of candidates ──────────────────────────

def _with_class_weights(model: Any) -> Any:
    model = clone(model)
    if "class_weight" in model.get_params(deep=False):
        model.set_params(class_weight="balanced")
    return model


def evaluate_candidates(
    candidates: list[Candidate],
    X: pd.DataFrame,
    y: pd.Series,
    cv_choice: CVChoice,
    profile: dict[str, Any],
    config: RuntimeConfig | None = None,
    seed: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Cross-validate every candidate on development data.

    Returns ``{"results": [...sorted best first], "failures": [...],
    "notes": [...], "config": RuntimeConfig, "smote_k": int | None}``.
    Each result holds the unfitted ``estimator``, a pipeline ``factory``
    and the cross-validated ``metrics``.
    """
    config = config or DEFAULT_CONFIG
    notes: list[str] = []
    smote_k = None
    if config.resampling == "smote":
        min_class = int(y.value_counts().min())
        smote_k = smote_k_neighbors(min_class, cv_choice.train_fraction)
        if smote_k is None:
            notes.append(
                f"SMOTE skipped: the smallest class has {min_class} development rows, "
                "too few to synthesise neighbours inside CV folds. "
                "Falling back to class_weight='balanced'.")
            config = replace(config, resampling=None, class_weight="balanced")
            candidates = [(n, _with_class_weights(m)) for n, m in candidates]
        else:
            notes.append(f"SMOTE-family oversampling inside each training fold (k_neighbors={smote_k}).")

    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for name, model in candidates:
        if verbose:
            print(f"[Modelling] Cross-validating: {name}")
        factory = make_pipeline_factory(model, profile, config, seed, smote_k)
        start = time.perf_counter()
        try:
            metrics = cross_validate_pipeline(factory, X, y, cv_choice.splitter)
        except Exception as exc:  # a failing candidate must not stop the agent
            failures.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
            if verbose:
                print(f"[Modelling] WARNING: {name} failed — {exc}")
            continue
        metrics["model"] = name
        metrics["fit_seconds"] = round(time.perf_counter() - start, 3)
        results.append({"name": name, "estimator": model, "factory": factory, "metrics": metrics})

    if not results:
        raise RuntimeError(f"All candidate models failed during cross-validation: {failures}")
    results.sort(key=lambda r: (r["metrics"]["balanced_accuracy"], r["metrics"]["f1_macro"]),
                 reverse=True)
    return {"results": results, "failures": failures, "notes": notes,
            "config": config, "smote_k": smote_k}


# ── ensemble ──────────────────────────────────────────────────────────

def build_ensemble(training_payload: dict[str, Any], top_k: int = 3) -> Candidate | None:
    """VotingClassifier over the top-k cross-validated (non-baseline) models."""
    real = [r for r in training_payload.get("results", [])
            if "Dummy" not in r["name"] and "Ensemble" not in r["name"]]
    top = real[:top_k]
    if len(top) < 2:
        return None
    estimators = [(r["name"], clone(r["estimator"])) for r in top]
    voting = "soft" if all(hasattr(m, "predict_proba") for _, m in estimators) else "hard"
    return (f"Ensemble_Top{len(estimators)}_{voting}", VotingClassifier(estimators=estimators, voting=voting))
