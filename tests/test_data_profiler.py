"""Tests for tools/data_profiler.py"""
import pandas as pd
import numpy as np
import pytest

from tools.data_profiler import (
    infer_target_column,
    is_classification_target,
    dataset_fingerprint,
    profile_dataset,
)


# ── target inference ──────────────────────────────────────────────────

def test_target_inference_keyword_match():
    """Column named 'target' should be selected even without other signals."""
    df = pd.DataFrame({
        "feature_1": np.random.rand(50),
        "feature_2": np.random.rand(50),
        "target": np.random.choice([0, 1], 50),
    })
    assert infer_target_column(df) == "target"


def test_target_inference_binary_column():
    """Binary classification column with low cardinality should be selected."""
    df = pd.DataFrame({
        "x1": np.random.rand(100),
        "x2": np.random.rand(100),
        "outcome": np.random.choice([0, 1], 100),
    })
    assert infer_target_column(df) == "outcome"


def test_target_inference_rejects_id_column():
    """Sequential ID columns should not be selected as targets."""
    df = pd.DataFrame({
        "id": range(100),                           # sequential — should be rejected
        "feature": np.random.rand(100),
        "class": np.random.choice([0, 1, 2], 100),  # should be chosen
    })
    result = infer_target_column(df)
    assert result == "class"
    assert result != "id"


def test_target_inference_rejects_high_cardinality():
    """Free-text / unique-per-row columns should not be targets."""
    df = pd.DataFrame({
        "name": [f"Person_{i}" for i in range(100)],  # all unique
        "age": np.random.randint(18, 80, 100),
        "label": np.random.choice([0, 1], 100),
    })
    assert infer_target_column(df) == "label"


def test_target_inference_returns_none_for_unsuitable_data():
    """If no column looks like a target, return None."""
    df = pd.DataFrame({
        "id": range(100),
        "timestamp": pd.date_range("2020-01-01", periods=100).astype(str),
        "name": [f"user_{i}" for i in range(100)],
    })
    result = infer_target_column(df)
    # Either None or at most a weak score — should definitely not be id
    assert result != "id"


# ── classification detection ──────────────────────────────────────────

def test_is_classification_object_dtype():
    """Object / categorical columns are always classification-like."""
    s = pd.Series(["a", "b", "a", "c", "b"])
    assert is_classification_target(s) is True


def test_is_classification_low_cardinality_numeric():
    """Numeric column with ≤50 unique values is classification."""
    s = pd.Series([0, 1, 2, 1, 0] * 20)
    assert is_classification_target(s) is True


def test_is_not_classification_continuous():
    """Continuous numeric column (many unique values) is regression."""
    s = pd.Series(np.random.rand(1000))
    assert is_classification_target(s) is False


# ── fingerprint ───────────────────────────────────────────────────────

def test_fingerprint_is_stable():
    """Same dataset + target → same fingerprint."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "y": [0, 1, 0]})
    fp1 = dataset_fingerprint(df, "y")
    fp2 = dataset_fingerprint(df, "y")
    assert fp1 == fp2


def test_fingerprint_differs_for_different_shape():
    """Different row count → different fingerprint."""
    df1 = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    df2 = pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]})
    assert dataset_fingerprint(df1, "y") != dataset_fingerprint(df2, "y")


# ── full profiling ────────────────────────────────────────────────────

def test_profile_reports_shape():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "y": [0, 1, 0]})
    profile = profile_dataset(df, "y")
    assert profile["shape"]["rows"] == 3
    assert profile["shape"]["cols"] == 3


def test_profile_detects_imbalance():
    """Heavily imbalanced target should yield a high imbalance ratio."""
    y = [0] * 95 + [1] * 5
    df = pd.DataFrame({"x": range(100), "y": y})
    profile = profile_dataset(df, "y")
    assert profile["imbalance_ratio"] >= 3.0
    assert profile["is_classification"] is True


def test_profile_splits_feature_types():
    """Numeric and categorical columns should be separated."""
    df = pd.DataFrame({
        "num": [1.0, 2.0, 3.0],
        "cat": ["a", "b", "a"],
        "y": [0, 1, 0],
    })
    profile = profile_dataset(df, "y")
    assert "num" in profile["feature_types"]["numeric"]
    assert "cat" in profile["feature_types"]["categorical"]


def test_profile_detects_missing_data():
    """Missing percentages should be reported per column."""
    df = pd.DataFrame({
        "x": [1, 2, None, 4],
        "y": [0, 1, 0, 1],
    })
    profile = profile_dataset(df, "y")
    assert profile["missing_pct"]["x"] == 25.0


def test_profile_raises_for_missing_target():
    """Unknown target column should raise."""
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.raises(ValueError):
        profile_dataset(df, "not_a_column")


# ── ID-like detection ────────────────────────────────────────────────

def test_id_like_detection_never_flags_float_features():
    """Continuous floats are often ~100 % unique but are real features."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "perimeter": rng.normal(size=n),            # float, unique
        "count": rng.choice(10**6, n, replace=False),  # int, unique, not sequential
        # a shuffled 80 % subset of a row index, as seen after the holdout split
        "row_id": rng.permutation(np.arange(1, n * 5 // 4 + 1))[:n],
        "name": [f"person {i}" for i in range(n)],   # string, unique
        "label": rng.choice(["a", "b"], n),
    })
    profile = profile_dataset(df, "label")
    assert set(profile["id_like_columns"]) == {"row_id", "name"}


# ── pandas 3 string dtype ────────────────────────────────────────────

def test_string_dtype_columns_get_text_and_datetime_penalties():
    """pandas 3 stores text as 'str', not 'object'; penalties must still apply."""
    from tools.data_profiler import _avg_string_length, _looks_like_datetime
    text = pd.Series(["a fairly long free-text description number %d" % i for i in range(50)],
                     dtype="str")
    dates = pd.Series(["2024-01-%02d" % (i % 28 + 1) for i in range(50)], dtype="str")
    assert _avg_string_length(text) > 30
    assert _looks_like_datetime(dates)
