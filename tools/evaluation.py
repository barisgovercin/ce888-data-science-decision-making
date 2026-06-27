"""
Evaluation tools — model comparison, visualisation, and reporting.

Enhancements:
  • Feature importance plot (for tree-based models)
  • Model comparison bar chart
  • Richer markdown report with decision trace
"""

import os
import json
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report


def save_json(path: str, obj: Any) -> None:
    """Write a JSON-serialisable object to disk."""

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)


# ── plots ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    out_path: str,
    title: str,
) -> None:
    """Save a confusion-matrix heat-map to disk."""
    fig, ax = plt.subplots(figsize=(max(4, len(labels)), max(4, len(labels))))
    ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(int(cm[i, j]), "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    all_metrics: List[Dict[str, Any]],
    out_path: str,
) -> None:
    """Bar chart comparing balanced accuracy across all candidate models."""
    names = [m["model"] for m in all_metrics]
    scores = [m["balanced_accuracy"] for m in all_metrics]

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.8), 4))
    colors = ["#2ecc71" if s == max(scores) else "#3498db" for s in scores]
    bars = ax.barh(names, scores, color=colors)
    ax.set_xlabel("Balanced Accuracy")
    ax.set_title("Model Comparison")
    ax.set_xlim(0, 1.05)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}", va="center", fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    training_payload: Dict[str, Any],
    out_path: str,
    top_k: int = 15,
) -> Optional[str]:
    """
    Extract and plot feature importances from the best tree-based model.
    Returns the path if successful, None otherwise.
    """
    best = training_payload.get("best", {})
    pipeline = best.get("pipeline")
    if pipeline is None:
        return None

    model = pipeline.named_steps.get("model")
    if not hasattr(model, "feature_importances_"):
        return None

    importances = model.feature_importances_

    # Get feature names from the preprocessor
    preprocessor = pipeline.named_steps.get("preprocess")
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"f_{i}" for i in range(len(importances))]

    # Sort and take top-k
    indices = np.argsort(importances)[::-1][:top_k]
    top_names = [str(feature_names[i]) for i in indices]
    top_vals = [importances[i] for i in indices]

    fig, ax = plt.subplots(figsize=(8, max(4, len(top_names) * 0.35)))
    ax.barh(top_names[::-1], top_vals[::-1], color="#e67e22")
    ax.set_xlabel("Importance")
    ax.set_title(f"Top-{top_k} Feature Importances ({best['name']})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return out_path


# ── evaluation ────────────────────────────────────────────────────────

def evaluate_best(
    training_payload: Dict[str, Any],
    output_dir: str,
) -> Dict[str, Any]:
    """
    Evaluate the best model: confusion matrix, classification report,
    feature importance, and model comparison chart.
    """
    best = training_payload["best"]
    all_metrics = training_payload["all_metrics"]

    y_test = best["y_test"]
    y_pred = best["y_pred"]

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted([str(x) for x in y_test.dropna().unique().tolist()])
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, labels, cm_path, f"Confusion Matrix: {best['name']}")

    # Classification report
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    # Model comparison chart
    comparison_path = os.path.join(output_dir, "model_comparison.png")
    plot_model_comparison(all_metrics, comparison_path)

    # Feature importance (if available)
    fi_path = os.path.join(output_dir, "feature_importance.png")
    fi_result = plot_feature_importance(training_payload, fi_path)

    return {
        "best_metrics": best["metrics"],
        "all_metrics": all_metrics,
        "confusion_matrix_path": cm_path,
        "model_comparison_path": comparison_path,
        "feature_importance_path": fi_result,
        "classification_report": cls_report,
    }


# ── markdown report ───────────────────────────────────────────────────

def write_markdown_report(
    out_path: str,
    ctx: Any,
    fingerprint: str,
    dataset_profile: Dict[str, Any],
    plan: List[str],
    eval_payload: Dict[str, Any],
    reflection: Dict[str, Any],
) -> None:
    """Write a comprehensive human-readable markdown report."""
    best = eval_payload["best_metrics"]

    def short_list(xs: List[str], n: int = 12) -> str:
        return ", ".join(xs[:n]) + (" ..." if len(xs) > n else "")

    numeric = dataset_profile.get("feature_types", {}).get("numeric", [])
    categorical = dataset_profile.get("feature_types", {}).get("categorical", [])
    notes = dataset_profile.get("notes", [])
    decisions = dataset_profile.get("plan_decisions", [])

    # All metrics table
    all_m = eval_payload.get("all_metrics", [])
    table_header = "| Model | Accuracy | Bal. Acc. | F1 (macro) |\n|-------|----------|-----------|------------|\n"
    table_rows = ""
    for m in all_m:
        table_rows += (
            f"| {m['model']} | {m['accuracy']:.3f} | "
            f"{m['balanced_accuracy']:.3f} | {m['f1_macro']:.3f} |\n"
        )

    md = f"""# Agentic Data Scientist — Run Report

**Run ID:** `{ctx.run_id}`  
**Started (UTC):** {ctx.started_at}  
**Dataset:** `{ctx.data_path}`  
**Target:** `{ctx.target}`  
**Fingerprint:** `{fingerprint}`  

---

## 1. Dataset Profile

| Property | Value |
|----------|-------|
| Rows | {dataset_profile["shape"]["rows"]} |
| Columns | {dataset_profile["shape"]["cols"]} |
| Classification | {dataset_profile.get("is_classification")} |
| Imbalance ratio | {dataset_profile.get("imbalance_ratio")} |
| Overall missing % | {dataset_profile.get("overall_missing_pct", "N/A")} |
| Numeric features | {len(numeric)} |
| Categorical features | {len(categorical)} |

**Numeric:** {short_list(numeric)}  
**Categorical:** {short_list(categorical)}  

### Observations
{chr(10).join([f"- {n}" for n in notes]) if notes else "- (none)"}

---

## 2. Plan & Decision Trace

### Execution Plan
{chr(10).join([f"{i+1}. `{t}`" for i, t in enumerate(plan)])}

### Key Decisions
{chr(10).join([f"- **{d['step']}**: {d['reason']}" for d in decisions]) if decisions else "- (none)"}

---

## 3. Results

### Best Model: `{best.get("model")}`

| Metric | Score |
|--------|-------|
| Accuracy | {best.get("accuracy", 0):.3f} |
| Balanced Accuracy | {best.get("balanced_accuracy", 0):.3f} |
| Macro F1 | {best.get("f1_macro", 0):.3f} |
| Macro Precision | {best.get("precision_macro", 0):.3f} |
| Macro Recall | {best.get("recall_macro", 0):.3f} |

### All Candidates
{table_header}{table_rows}

---

## 4. Reflection

**Status:** {reflection.get("status", "N/A")}  
**Re-plan recommended:** {reflection.get("replan_recommended", False)}  

### Issues
{chr(10).join([f"- {s}" for s in reflection.get("issues", [])]) if reflection.get("issues") else "- None identified"}

### Suggestions
{chr(10).join([f"- {s}" for s in reflection.get("suggestions", [])]) if reflection.get("suggestions") else "- None"}

---

## 5. Artefacts

- Confusion matrix: `confusion_matrix.png`
- Model comparison: `model_comparison.png`
- Feature importance: `{eval_payload.get("feature_importance_path") or "N/A"}`
- EDA summary: `eda_summary.json`
- Plan: `plan.json`
- Metrics: `metrics.json`
- Reflection: `reflection.json`
- Decision trace: `decision_trace.json`

"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)