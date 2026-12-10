"""
Data Profiler — Dataset-agnostic profiling and signal extraction.

Produces a structured profile dict consumed by the planner and reflector.
Enhancements over the skeleton:
  • Correlation analysis (highly correlated feature pairs)
  • Outlier detection (IQR-based)
  • Cardinality classification per column
  • Richer notes with actionable warnings
"""

import hashlib
import warnings
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import numpy as np


# ── target inference ──────────────────────────────────────────────────
#
# Fully dataset-agnostic target inference.  Every signal is either
# structural (dtype, cardinality, position) or statistical (uniqueness
# ratio, sequential pattern, string length).  No column name is ever
# hardcoded as "non-target".  The only name-based signal is a broad
# keyword list that *boosts* likely targets — it never *excludes*
# anything.

# Broad semantic keywords that commonly appear in target column names.
# Only used as a positive boost; absence does NOT penalise.
# Excluded overly-generic terms (state, type, category) which appear in
# feature names too often (e.g. "State-gov" in Adult dataset).
TARGET_KEYWORDS = [
    # generic ML
    "target", "label", "class", "y", "outcome", "output",
    # domain-common
    "result", "quality", "rating", "score", "grade",
    "survived", "survival", "diagnosis", "diagnosed",
    "approved", "accepted", "rejected", "default", "defaulted",
    "churn", "churned", "attrition",
    "fraud", "fraudulent", "spam", "malignant", "benign",
    "sentiment", "polarity", "emotion",
    "cluster", "segment",
    "species", "breed", "variety",
    "level", "tier",
    "stage", "phase",
    "response", "answer", "decision",
    "purchased", "bought", "clicked", "converted",
    "admitted", "enrolled", "passed", "failed",
    "positive", "negative", "risk",
    "edibility", "edible",
]


def _semantic_score(col_name: str) -> float:
    """
    Positive boost based on column name matching target keywords.
    Returns 0.0 if no match (never negative — we don't exclude by name).
    """
    lower = col_name.lower().strip()
    tokens = set(lower.replace("_", " ").replace("-", " ").replace(".", " ").split())

    # Exact token match is the strongest signal
    if tokens & set(TARGET_KEYWORDS):
        return 1.0

    # Substring match (e.g. "is_fraud" contains "fraud")
    for kw in TARGET_KEYWORDS:
        if len(kw) >= 4 and kw in lower:      # avoid short spurious matches
            return 0.6

    return 0.0


def _is_sequential(series: pd.Series, sample_size: int = 200) -> bool:
    """
    Detect auto-increment / sequential integer columns (likely row IDs).
    Checks whether sorted differences are overwhelmingly constant.
    """
    if not pd.api.types.is_numeric_dtype(series):
        return False
    s = series.dropna()
    if len(s) < 10:
        return False
    s = s.head(sample_size).sort_values()
    diffs = s.diff().dropna()
    if diffs.empty:
        return False
    # If >90 % of diffs equal the mode → sequential
    mode_count = (diffs == diffs.mode().iloc[0]).sum()
    return (mode_count / len(diffs)) > 0.90


def _is_dense_integer_index(series: pd.Series, min_density: float = 0.5) -> bool:
    """
    Unique integers that fill most of their own range (e.g. 1..n, or a
    shuffled subset of it after a train/test split) look like a row index.
    Unique integers spread over a wide range (counts, amounts) do not.
    """
    s = series.dropna()
    if s.empty or s.nunique() < len(s):
        return False
    span = float(s.max() - s.min() + 1)
    return span > 0 and s.nunique() / span >= min_density


def _is_text(series: pd.Series) -> bool:
    """Object or string dtype (pandas 3 stores text as 'str', not 'object')."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _avg_string_length(series: pd.Series, sample_size: int = 300) -> float:
    """Average string length of non-null values (0.0 for non-text columns)."""
    if not _is_text(series):
        return 0.0
    sample = series.dropna().head(sample_size).astype(str)
    if sample.empty:
        return 0.0
    return float(sample.str.len().mean())


def _looks_like_datetime(series: pd.Series, sample_size: int = 200) -> bool:
    """Try parsing a sample as datetime; if >60 % succeed → datetime-like."""
    if not _is_text(series):
        return False
    sample = series.dropna().head(sample_size)
    if sample.empty:
        return False
    # ``infer_datetime_format`` was a deprecated no-op; pandas' default
    # inference is identical.  Silence only its per-element fallback notice.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Could not infer format", category=UserWarning)
        parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() > 0.60


def _score_column(
    col: str,
    series: pd.Series,
    n_rows: int,
    n_cols: int,
    col_index: int,
) -> Tuple[float, Dict[str, float]]:
    """
    Score a single column for target-likelihood.

    Returns (total_score, breakdown_dict).
    All sub-scores are additive.  Penalties are negative.
    """
    breakdown: Dict[str, float] = {}
    n_unique = series.nunique(dropna=True)
    unique_ratio = n_unique / max(n_rows, 1)
    missing_pct = series.isna().mean()

    # ── positive signals ──────────────────────────────────────────────

    # 1. Semantic name match (0.0 – 1.0)
    sem = _semantic_score(col)
    breakdown["semantic"] = sem

    # 2. Cardinality score: low unique ratio → more likely target
    #    Binary (2 values) is by far the strongest structural signal.
    if n_unique == 2:
        card = 0.80
    elif n_unique <= 10:
        card = 0.40
    elif n_unique <= 30:
        card = 0.20
    elif unique_ratio < 0.05:
        card = 0.10
    else:
        card = 0.0
    breakdown["cardinality"] = card

    # 3. Integer-coded signal: small integers like 0/1 or 1-5 often
    #    indicate an encoded target.
    int_coded = 0.0
    if pd.api.types.is_integer_dtype(series) and n_unique <= 20:
        int_coded = 0.15
    breakdown["int_coded"] = int_coded

    # 4. Position: last column gets a meaningful bonus (strong convention,
    #    especially in UCI and header-less datasets).
    pos = 0.30 if col_index == n_cols - 1 else 0.0
    breakdown["position"] = pos

    # 5. Low missingness bonus: targets usually have few missing values
    if missing_pct == 0.0:
        miss_bonus = 0.05
    elif missing_pct < 0.02:
        miss_bonus = 0.02
    else:
        miss_bonus = 0.0
    breakdown["low_missing_bonus"] = miss_bonus

    # ── negative signals (penalties) ──────────────────────────────────

    # 6. High cardinality penalty (IDs, names, free text)
    if unique_ratio > 0.50:
        high_card_pen = -0.80
    elif unique_ratio > 0.30:
        high_card_pen = -0.40
    else:
        high_card_pen = 0.0
    breakdown["high_card_penalty"] = high_card_pen

    # 7. Sequential / auto-increment penalty
    seq_pen = -0.90 if _is_sequential(series) else 0.0
    breakdown["sequential_penalty"] = seq_pen

    # 8. Long-string penalty (names, addresses, descriptions)
    avg_len = _avg_string_length(series)
    if avg_len > 30:
        str_pen = -0.70
    elif avg_len > 15:
        str_pen = -0.30
    else:
        str_pen = 0.0
    breakdown["long_string_penalty"] = str_pen

    # 9. Datetime penalty
    dt_pen = -0.80 if _looks_like_datetime(series) else 0.0
    breakdown["datetime_penalty"] = dt_pen

    # 10. High missingness penalty
    if missing_pct > 0.40:
        miss_pen = -0.60
    elif missing_pct > 0.20:
        miss_pen = -0.20
    else:
        miss_pen = 0.0
    breakdown["high_missing_penalty"] = miss_pen

    # 11. Constant column penalty (only 1 unique value → useless target)
    const_pen = -1.0 if n_unique <= 1 else 0.0
    breakdown["constant_penalty"] = const_pen

    # 12. Float with high precision → more likely a continuous feature
    float_pen = 0.0
    if pd.api.types.is_float_dtype(series) and n_unique > 30:
        float_pen = -0.25
    breakdown["continuous_float_penalty"] = float_pen

    total = sum(breakdown.values())
    return total, breakdown


def infer_target_column(df: pd.DataFrame) -> Optional[str]:
    """
    Dataset-agnostic target inference via multi-signal scoring.

    Every column is scored on purely structural and statistical
    properties.  The column with the highest positive score is returned.
    If no column scores above zero the function returns None and the
    agent will ask the user to specify the target.

    The full score breakdown is logged for transparency.
    """
    n_rows, n_cols = df.shape
    results: List[Tuple[str, float, Dict[str, float]]] = []

    for idx, col in enumerate(df.columns):
        score, breakdown = _score_column(col, df[col], n_rows, n_cols, idx)
        results.append((col, score, breakdown))

    # Sort by score descending
    results.sort(key=lambda x: x[1], reverse=True)

    # Debug-friendly: store the scoreboard on the function for inspection
    infer_target_column._last_scoreboard = results

    if not results or results[0][1] <= 0:
        return None

    return results[0][0]


def is_classification_target(series: pd.Series) -> bool:
    """Determine whether a target column is classification-like."""
    if _is_text(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return True
    uniq = series.nunique(dropna=True)
    return uniq <= 50


# ── fingerprint ───────────────────────────────────────────────────────

def dataset_fingerprint(df: pd.DataFrame, target: str) -> str:
    """Create a stable fingerprint for memory lookups."""
    cols = ",".join(df.columns.astype(str).tolist())
    shape = f"{df.shape[0]}x{df.shape[1]}"
    base = f"{shape}|{target}|{cols}"
    # hashlib (not the built-in hash()) so the value is identical across
    # processes; built-in str hashing is salted per interpreter run.
    digest = hashlib.sha256(base.encode("utf-8")).hexdigest()
    return f"fp_{digest[:12]}"


# ── correlation analysis ──────────────────────────────────────────────

def _find_high_correlations(
    df: pd.DataFrame,
    numeric_cols: List[str],
    threshold: float = 0.90,
) -> List[Dict[str, Any]]:
    """Return pairs of numeric columns with correlation above threshold."""
    if len(numeric_cols) < 2:
        return []

    try:
        corr = df[numeric_cols].corr().abs()
    except Exception:
        return []

    pairs = []
    seen = set()
    for i, c1 in enumerate(numeric_cols):
        for j, c2 in enumerate(numeric_cols):
            if i >= j:
                continue
            val = corr.iloc[i, j]
            if val >= threshold and (c1, c2) not in seen:
                pairs.append({"col_a": c1, "col_b": c2, "correlation": round(float(val), 4)})
                seen.add((c1, c2))
    return pairs


# ── outlier detection ─────────────────────────────────────────────────

def _detect_outlier_columns(
    df: pd.DataFrame,
    numeric_cols: List[str],
    iqr_factor: float = 1.5,
    outlier_pct_threshold: float = 5.0,
) -> List[Dict[str, Any]]:
    """Flag numeric columns where outlier percentage exceeds threshold."""
    flagged = []
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        n_outliers = int(((s < lower) | (s > upper)).sum())
        pct = round(100.0 * n_outliers / len(s), 2)
        if pct > outlier_pct_threshold:
            flagged.append({"column": col, "outlier_pct": pct, "n_outliers": n_outliers})
    return flagged


# ── main profiler ─────────────────────────────────────────────────────

def profile_dataset(df: pd.DataFrame, target: str) -> Dict[str, Any]:
    """
    Produce a comprehensive dataset profile.

    Parameters
    ----------
    df : DataFrame
        The full dataset (features + target).
    target : str
        Name of the target column.

    Returns
    -------
    dict
        Structured profile consumed by the planner and reflector.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset columns.")

    y = df[target]
    profile: Dict[str, Any] = {}

    # Shape
    profile["shape"] = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}
    profile["columns"] = df.columns.astype(str).tolist()

    # Missing percentages (0-100 scale)
    missing = (df.isna().mean() * 100).round(2).to_dict()
    profile["missing_pct"] = {str(k): float(v) for k, v in missing.items()}
    profile["overall_missing_pct"] = round(float(df.isna().mean().mean() * 100), 2)

    # Target info
    profile["target"] = str(target)
    profile["target_dtype"] = str(y.dtype)
    profile["is_classification"] = bool(is_classification_target(y))

    # Feature types
    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.astype(str).tolist()
    cat_cols = [c for c in X.columns.astype(str).tolist() if c not in numeric_cols]

    profile["feature_types"] = {"numeric": numeric_cols, "categorical": cat_cols}
    profile["n_unique_by_col"] = {
        str(c): int(df[c].nunique(dropna=True)) for c in df.columns.astype(str)
    }

    # Notes
    notes: List[str] = []
    rows = profile["shape"]["rows"]
    cols = profile["shape"]["cols"]

    if rows < 1000:
        notes.append("Small dataset (<1000 rows): prefer simpler models / guard against overfitting.")
    if cols > 100:
        notes.append("High dimensionality (>100 columns): watch one-hot expansion and overfitting.")
    if profile["overall_missing_pct"] > 10:
        notes.append(f"Significant overall missingness ({profile['overall_missing_pct']:.1f}%).")

    # High-correlation pairs
    high_corr = _find_high_correlations(df, numeric_cols, threshold=0.90)
    profile["high_correlations"] = high_corr
    if high_corr:
        pair_strs = [f"{p['col_a']}-{p['col_b']} ({p['correlation']})" for p in high_corr[:5]]
        notes.append(f"Highly correlated feature pairs detected: {', '.join(pair_strs)}.")

    # Outliers
    outlier_cols = _detect_outlier_columns(df, numeric_cols)
    profile["outlier_columns"] = outlier_cols
    if outlier_cols:
        out_strs = [f"{o['column']} ({o['outlier_pct']}%)" for o in outlier_cols[:5]]
        notes.append(f"Columns with notable outliers: {', '.join(out_strs)}.")

    # ID-like columns: ≥98 % unique *and* either non-numeric (names, codes)
    # or an integer auto-increment.  Floats are never ID-like: continuous
    # measurements are routinely ~100 % unique (e.g. Dry Bean, Ionosphere).
    def _is_id_like(c: str) -> bool:
        if c == target or profile["n_unique_by_col"].get(c, 0) / max(rows, 1) < 0.98:
            return False
        s = df[c]
        if pd.api.types.is_float_dtype(s) or pd.api.types.is_bool_dtype(s):
            return False
        if pd.api.types.is_integer_dtype(s):
            return _is_dense_integer_index(s)
        return True

    id_like = [c for c in df.columns.astype(str) if _is_id_like(c)]
    profile["id_like_columns"] = id_like
    if id_like:
        notes.append(f"ID-like columns detected (will be excluded): {id_like}.")

    profile["notes"] = notes

    # Class balance
    if profile["is_classification"]:
        vc = y.value_counts(dropna=False)
        profile["class_counts"] = {str(k): int(v) for k, v in vc.items()}
        if len(vc) >= 2:
            ratio = float(vc.max() / max(vc.min(), 1))
        else:
            ratio = 1.0
        profile["imbalance_ratio"] = round(ratio, 3)
        profile["n_classes"] = int(y.nunique(dropna=True))
        if ratio >= 3.0:
            notes.append(
                f"Imbalance detected (ratio={ratio:.1f}): "
                "prioritise macro metrics / balanced accuracy."
            )
    else:
        profile["class_counts"] = None
        profile["imbalance_ratio"] = None
        profile["n_classes"] = None
        notes.append("Non-classification target detected: this template focuses on classification.")

    return profile