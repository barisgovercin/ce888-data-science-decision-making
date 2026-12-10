"""
Evaluation protocol — keeps the final holdout away from every decision.

The agent works on two disjoint parts of the data:

* the **development** part, used for profiling, planning, model ranking,
  reflection and re-planning through cross-validation;
* the **holdout** part, wrapped in :class:`LockedHoldout`, which can be
  scored exactly once, after the final model has been chosen.

Cross-validation is cost-aware: 5 folds up to 10 000 development rows,
3 folds up to 50 000 and a single stratified 80/20 validation split
beyond that.  Fold counts never exceed the size of the smallest class.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split,
)

MEDIUM_ROWS = 10_000
LARGE_ROWS = 50_000
DEFAULT_FOLDS = 5
MEDIUM_FOLDS = 3
REPEATS = 3
VALIDATION_FRACTION = 0.2


# ── splitting ─────────────────────────────────────────────────────────

@dataclass
class SplitResult:
    dev: pd.DataFrame
    holdout: pd.DataFrame
    stratified: bool
    n_dropped_missing_target: int


def split_holdout(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> SplitResult:
    """Drop rows without a target, then carve out a (stratified) holdout."""
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found.")
    mask = df[target].notna()
    n_dropped = int((~mask).sum())
    data = df.loc[mask]

    counts = data[target].value_counts()
    stratified = len(counts) > 1 and int(counts.min()) >= 2
    if stratified:
        try:
            dev, holdout = train_test_split(
                data, test_size=test_size, random_state=seed, stratify=data[target],
            )
        except ValueError:
            # e.g. the holdout would be smaller than the number of classes
            stratified = False
    if not stratified:
        dev, holdout = train_test_split(data, test_size=test_size, random_state=seed)
    return SplitResult(dev=dev, holdout=holdout, stratified=stratified,
                       n_dropped_missing_target=n_dropped)


# ── cross-validation scheme ───────────────────────────────────────────

@dataclass
class CVChoice:
    splitter: Any
    n_folds: int
    description: str
    train_fraction: float  # share of the development rows each fit sees


def choose_cv(
    y: pd.Series,
    seed: int,
    repeated: bool = False,
    medium_rows: int = MEDIUM_ROWS,
    large_rows: int = LARGE_ROWS,
) -> CVChoice:
    """Pick a validation scheme that fits the size and class balance of *y*."""
    n = len(y)
    min_class = int(y.value_counts().min()) if n else 0
    can_stratify = y.nunique() > 1 and min_class >= 2

    if n > large_rows:
        if can_stratify:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
            desc = f"single stratified {int((1 - VALIDATION_FRACTION) * 100)}/{int(VALIDATION_FRACTION * 100)} validation split (>{large_rows} rows)"
        else:
            splitter = ShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=seed)
            desc = "single random validation split (not stratified: a class has <2 rows)"
        return CVChoice(splitter, 1, desc, 1 - VALIDATION_FRACTION)

    k = DEFAULT_FOLDS if n <= medium_rows else MEDIUM_FOLDS
    if not can_stratify:
        k = max(2, min(k, n))
        return CVChoice(KFold(n_splits=k, shuffle=True, random_state=seed), k,
                        f"{k}-fold CV (not stratified: a class has <2 rows)", (k - 1) / k)

    k = max(2, min(k, min_class))
    if repeated:
        splitter = RepeatedStratifiedKFold(n_splits=k, n_repeats=REPEATS, random_state=seed)
        return CVChoice(splitter, k * REPEATS,
                        f"repeated stratified {k}-fold CV ({REPEATS} repeats)", (k - 1) / k)
    return CVChoice(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed), k,
                    f"stratified {k}-fold CV", (k - 1) / k)


# ── cross-validated scoring ───────────────────────────────────────────

_SCALAR_METRICS: dict[str, Callable[[Any, Any], float]] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "f1_macro": lambda t, p: f1_score(t, p, average="macro", zero_division=0),
    "precision_macro": lambda t, p: precision_score(t, p, average="macro", zero_division=0),
    "recall_macro": lambda t, p: recall_score(t, p, average="macro", zero_division=0),
}


def _labels(y: pd.Series) -> list:
    return sorted(pd.unique(y.dropna()).tolist())


def cross_validate_pipeline(
    make_pipeline: Callable[[], Any],
    X: pd.DataFrame,
    y: pd.Series,
    cv: Any,
) -> dict[str, Any]:
    """
    Fit a fresh pipeline per fold and score it on the held-out fold.

    Scalar metrics are fold means (with standard deviations); per-class
    F1 is computed on the pooled out-of-fold predictions.
    """
    labels = _labels(y)
    scores: dict[str, list[float]] = {m: [] for m in _SCALAR_METRICS}
    train_acc: list[float] = []
    pooled_true: list[Any] = []
    pooled_pred: list[Any] = []

    for train_idx, val_idx in cv.split(X, y):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        pipe = make_pipeline()
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_va)
        for name, fn in _SCALAR_METRICS.items():
            scores[name].append(float(fn(y_va, pred)))
        train_acc.append(float(accuracy_score(y_tr, pipe.predict(X_tr))))
        pooled_true.extend(y_va.tolist())
        pooled_pred.extend(list(pred))

    result: dict[str, Any] = {"evaluation": "cross_validation", "n_folds": len(train_acc)}
    for name, values in scores.items():
        result[name] = float(np.mean(values))
        result[f"{name}_std"] = float(np.std(values))
    result["train_accuracy"] = float(np.mean(train_acc))
    per_class = f1_score(pooled_true, pooled_pred, labels=labels, average=None, zero_division=0)
    result["per_class_f1"] = {str(c): round(float(f), 4) for c, f in zip(labels, per_class, strict=True)}
    return result


# ── uncertainty ───────────────────────────────────────────────────────

def bootstrap_ci(
    y_true: Sequence,
    y_pred: Sequence,
    metric_fn: Callable[[Any, Any], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a classification metric."""
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(t)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = metric_fn(t[idx], p[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ── the locked holdout ────────────────────────────────────────────────

class LockedHoldout:
    """
    The final test data.  It can be scored once; a second attempt raises.

    Nothing in the agent reads the wrapped data directly — the only way to
    use it is :meth:`evaluate`, which the orchestrator calls after the
    final model has been chosen on development data.
    """

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        self._X = X
        self._y = y
        self._n_evaluations = 0
        self.last_predictions: tuple[pd.Series, np.ndarray] | None = None

    @property
    def n_evaluations(self) -> int:
        return self._n_evaluations

    @property
    def n_rows(self) -> int:
        return len(self._y)

    def evaluate(
        self,
        fitted_pipeline: Any,
        model_name: str,
        seed: int = 0,
        n_boot: int = 1000,
    ) -> dict[str, Any]:
        if self._n_evaluations:
            raise RuntimeError("The holdout has already been evaluated; it may be used only once.")
        self._n_evaluations += 1

        y_true = self._y
        y_pred = fitted_pipeline.predict(self._X)
        labels = sorted(set(_labels(y_true)) | set(pd.unique(pd.Series(y_pred)).tolist()))

        result: dict[str, Any] = {"model": model_name, "evaluation": "holdout", "n": int(len(y_true))}
        for name, fn in _SCALAR_METRICS.items():
            result[name] = float(fn(y_true, y_pred))

        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0)
        result["per_class"] = {
            str(c): {"precision": round(float(p), 4), "recall": round(float(r), 4),
                     "f1": round(float(f), 4), "support": int(s)}
            for c, p, r, f, s in zip(labels, prec, rec, f1, sup, strict=True)
        }
        result["per_class_f1"] = {k: v["f1"] for k, v in result["per_class"].items()}
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        result["confusion_matrix"] = {"labels": [str(c) for c in labels], "matrix": cm.tolist()}
        result["ci95"] = {
            name: list(bootstrap_ci(y_true, y_pred, _SCALAR_METRICS[name], n_boot=n_boot, seed=seed))
            for name in ("f1_macro", "balanced_accuracy")
        }
        result["ci_method"] = f"percentile bootstrap, {n_boot} resamples, seed {seed}"
        self.last_predictions = (y_true, np.asarray(y_pred))
        return result
