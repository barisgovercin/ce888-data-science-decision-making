"""
Modelling tools — preprocessing, model selection, training, and ensembles.

Enhancements over the skeleton:
  • SMOTE oversampling (optional, triggered by plan)
  • Train-set accuracy recorded for overfitting detection
  • Per-class F1 scores recorded for the reflector
  • VotingClassifier ensemble support
  • Adaptive model pool based on dataset characteristics
"""

from typing import Any, Dict, List, Optional, Tuple

import os
import warnings
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# SMOTE is optional — works without imbalanced-learn installed
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

warnings.filterwarnings("ignore", category=UserWarning)


# ── preprocessing ─────────────────────────────────────────────────────

def build_preprocessor(profile: Dict[str, Any]) -> ColumnTransformer:
    """Build a ColumnTransformer adapted to the dataset profile."""
    num_cols = profile["feature_types"]["numeric"]
    cat_cols = profile["feature_types"]["categorical"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True)),
    ])

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
    )


# ── model selection ───────────────────────────────────────────────────

def select_models(
    profile: Dict[str, Any],
    seed: int = 42,
) -> List[Tuple[str, Any]]:
    """
    Choose candidate models based on dataset characteristics.

    Adapts the pool to dataset size, imbalance, and dimensionality.
    """
    rows = profile["shape"]["rows"]
    cols = profile["shape"]["cols"]
    imb = float(profile.get("imbalance_ratio") or 1.0)
    class_weight = "balanced" if imb >= 3.0 else None

    candidates: List[Tuple[str, Any]] = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
    ]

    # Logistic regression — always included
    candidates.append((
        "LogisticRegression",
        LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=seed,
        ),
    ))

    # KNN — good for small-medium datasets
    if rows <= 20_000:
        candidates.append((
            "KNN",
            KNeighborsClassifier(n_neighbors=min(7, max(3, rows // 50))),
        ))

    # Decision Tree — interpretable baseline
    candidates.append((
        "DecisionTree",
        DecisionTreeClassifier(
            max_depth=min(10, max(3, cols // 2)),
            class_weight=class_weight,
            random_state=seed,
        ),
    ))

    # Random Forest — workhorse
    n_estimators = 200 if rows < 5000 else 300
    candidates.append((
        "RandomForest",
        RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
            class_weight=class_weight,
        ),
    ))

    # Extra Trees — often complements RF
    candidates.append((
        "ExtraTrees",
        ExtraTreesClassifier(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=-1,
            class_weight=class_weight,
        ),
    ))

    # Gradient Boosting — strong but slower
    if rows <= 50_000:
        candidates.append((
            "GradientBoosting",
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=4,
                random_state=seed,
            ),
        ))

    # SVC — only for smaller problems
    if rows <= 15_000 and cols <= 150:
        candidates.append((
            "SVC_RBF",
            SVC(
                kernel="rbf",
                probability=True,
                class_weight=class_weight,
                random_state=seed,
            ),
        ))

    return candidates


# ── training ──────────────────────────────────────────────────────────

def _compute_metrics(
    name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_train: pd.Series = None,
    y_train_pred: np.ndarray = None,
) -> Dict[str, Any]:
    """Compute a comprehensive metrics dictionary for one model."""
    metrics: Dict[str, Any] = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    # Train accuracy for overfitting detection
    if y_train is not None and y_train_pred is not None:
        metrics["train_accuracy"] = float(accuracy_score(y_train, y_train_pred))

    # Per-class F1 for the reflector
    try:
        classes = sorted(y_true.dropna().unique().tolist())
        per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0, labels=classes)
        metrics["per_class_f1"] = {
            str(c): round(float(f), 4) for c, f in zip(classes, per_f1)
        }
    except Exception:
        metrics["per_class_f1"] = {}

    return metrics


def train_models(
    df: pd.DataFrame,
    target: str,
    preprocessor: ColumnTransformer,
    candidates: List[Tuple[str, Any]],
    seed: int,
    test_size: float,
    output_dir: str,
    verbose: bool = True,
    use_smote: bool = False,
    use_cv: bool = False,
) -> Dict[str, Any]:
    """
    Train all candidate models and return results sorted by performance.

    Parameters
    ----------
    use_smote : bool
        If True and imblearn is installed, apply SMOTE to training data.
    use_cv : bool
        If True, also compute cross-validated scores (for small datasets).
    """
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found.")

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    # Drop rows with missing target
    mask = ~y.isna()
    X, y = X.loc[mask], y.loc[mask]

    # Stratify if possible
    stratify = y if (y.nunique(dropna=True) > 1 and y.value_counts().min() >= 2) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify,
    )

    # Determine if SMOTE is feasible: needs at least 2 samples in smallest class
    smote_k_neighbors = None
    smote_feasible = False
    if use_smote and HAS_SMOTE:
        min_class_count = int(y_train.value_counts().min())
        if min_class_count >= 2:
            # SMOTE needs k_neighbors < min_class_count
            smote_k_neighbors = min(5, max(1, min_class_count - 1))
            smote_feasible = True
        else:
            if verbose:
                print(
                    f"[Modelling] SMOTE skipped: smallest class has only "
                    f"{min_class_count} sample(s) — need ≥2."
                )

    results: List[Dict[str, Any]] = []

    for name, model in candidates:
        if verbose:
            print(f"[Modelling] Training: {name}")

        try:
            # Build pipeline (with optional SMOTE, adaptive k_neighbors)
            if smote_feasible and "Dummy" not in name:
                pipe = ImbPipeline(steps=[
                    ("preprocess", preprocessor),
                    ("smote", SMOTE(
                        random_state=seed,
                        k_neighbors=smote_k_neighbors,
                    )),
                    ("model", model),
                ])
            else:
                pipe = Pipeline(steps=[
                    ("preprocess", preprocessor),
                    ("model", model),
                ])

            pipe.fit(X_train, y_train)

            y_pred = pipe.predict(X_test)
            y_train_pred = pipe.predict(X_train)

            metrics = _compute_metrics(
                name, y_test, y_pred,
                y_train=y_train, y_train_pred=y_train_pred,
            )

            # Optional cross-validation
            if use_cv and "Dummy" not in name:
                try:
                    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    cv_scores = cross_val_score(
                        pipe, X_train, y_train,
                        cv=cv, scoring="balanced_accuracy", n_jobs=-1,
                    )
                    metrics["cv_balanced_accuracy_mean"] = float(cv_scores.mean())
                    metrics["cv_balanced_accuracy_std"] = float(cv_scores.std())
                except Exception:
                    pass

            results.append({
                "name": name,
                "pipeline": pipe,
                "metrics": metrics,
                "X_test": X_test,
                "y_test": y_test,
                "y_pred": y_pred,
            })

        except Exception as e:
            if verbose:
                print(f"[Modelling] WARNING: {name} failed — {e}")
            continue

    if not results:
        raise RuntimeError("All models failed during training.")

    # Sort by balanced accuracy → macro F1
    results.sort(
        key=lambda r: (
            r["metrics"]["balanced_accuracy"],
            r["metrics"]["f1_macro"],
        ),
        reverse=True,
    )

    return {
        "results": results,
        "best": results[0],
        "all_metrics": [r["metrics"] for r in results],
    }


# ── ensemble builder ──────────────────────────────────────────────────

def build_ensemble(
    training_payload: Dict[str, Any],
    top_k: int = 3,
) -> Optional[Tuple[str, Any]]:
    """
    Build a VotingClassifier from the raw model objects of the top-k
    trained pipelines.

    Extracts just the 'model' step from each pipeline so the ensemble
    can be wrapped in a *single* Pipeline(preprocess → ensemble) by
    train_models — avoiding the double-preprocessing bug.

    Returns (name, raw_ensemble_estimator) or None.
    """
    results = training_payload.get("results", [])
    # Exclude Dummy and any previous ensemble from consideration
    real = [r for r in results
            if "Dummy" not in r["name"] and "Ensemble" not in r["name"]]
    top = real[:top_k]

    if len(top) < 2:
        return None

    # Extract raw model objects (not full pipelines)
    from sklearn.base import clone
    estimators = []
    for r in top:
        pipe = r["pipeline"]
        raw_model = pipe.named_steps.get("model")
        if raw_model is None:
            continue
        # Clone to get a fresh unfitted copy
        estimators.append((r["name"], clone(raw_model)))

    if len(estimators) < 2:
        return None

    # Check predict_proba support for soft voting
    all_proba = all(hasattr(m, "predict_proba") for _, m in estimators)
    voting = "soft" if all_proba else "hard"

    ensemble = VotingClassifier(
        estimators=estimators,
        voting=voting,
    )

    return (f"Ensemble_Top{top_k}_{voting}", ensemble)


# ── replan-aware model selection ──────────────────────────────────────

def select_models_replan(
    profile: Dict[str, Any],
    seed: int = 42,
    attempt: int = 1,
) -> List[Tuple[str, Any]]:
    """
    Alternative model pool for replan iterations.

    Changes hyperparameters to explore different regions of model space
    compared to the initial run.
    """
    imb = float(profile.get("imbalance_ratio") or 1.0)
    class_weight = "balanced" if imb >= 3.0 else None

    candidates: List[Tuple[str, Any]] = [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
    ]

    # More regularised LR
    candidates.append((
        "LogisticRegression_L1",
        LogisticRegression(
            solver="saga",
            max_iter=3000, C=0.5, l1_ratio=1.0,
            class_weight=class_weight,
            random_state=seed + attempt,
        ),
    ))

    # Shallower, more conservative trees
    candidates.append((
        "RandomForest_Conservative",
        RandomForestClassifier(
            n_estimators=500,
            max_depth=6,
            min_samples_leaf=5,
            random_state=seed + attempt,
            n_jobs=-1,
            class_weight=class_weight,
        ),
    ))

    # ExtraTrees with different depth
    candidates.append((
        "ExtraTrees_Deep",
        ExtraTreesClassifier(
            n_estimators=400,
            max_depth=12,
            random_state=seed + attempt,
            n_jobs=-1,
            class_weight=class_weight,
        ),
    ))

    # Gradient Boosting with lower learning rate (more conservative)
    candidates.append((
        "GradientBoosting_Tuned",
        GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed + attempt,
        ),
    ))

    # KNN with different k
    candidates.append((
        "KNN_Tuned",
        KNeighborsClassifier(n_neighbors=11, weights="distance"),
    ))

    return candidates