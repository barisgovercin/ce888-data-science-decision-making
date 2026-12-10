"""
Evaluation artefacts — plots, JSON helpers and the markdown run report.

The report keeps two kinds of numbers apart:

* **model selection** scores, cross-validated on development data, which
  drove every decision; and
* the **final holdout** scores, computed once for the selected model.
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_json(path: str, obj: Any) -> None:
    """Write a JSON-serialisable object to disk (NumPy types converted)."""

    def _default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)


# ── plots ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: str, title: str) -> None:
    """Save a confusion-matrix heat-map to disk."""
    size = max(4, len(labels))
    fig, ax = plt.subplots(figsize=(size, size))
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
            ax.text(j, i, format(int(cm[i, j]), "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(leaderboard: list[dict[str, Any]], out_path: str) -> None:
    """Horizontal bars of cross-validated balanced accuracy (± fold std)."""
    names = [f"{m['model']} (it {m.get('iteration', 1)})" for m in leaderboard]
    scores = [m["balanced_accuracy"] for m in leaderboard]
    errors = [m.get("balanced_accuracy_std", 0.0) for m in leaderboard]
    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.4)))
    best = max(scores)
    colours = ["#2ca02c" if s == best else "#1f77b4" for s in scores]
    ax.barh(names[::-1], scores[::-1], xerr=errors[::-1], color=colours[::-1], capsize=2)
    ax.set_xlabel("Balanced accuracy (cross-validated on development data)")
    ax.set_title("Model selection")
    ax.set_xlim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _feature_names(pipeline: Any, n: int) -> list[str]:
    for getter in (lambda: pipeline[:-1].get_feature_names_out(),
                   lambda: pipeline.named_steps["preprocess"].get_feature_names_out()):
        try:
            names = list(getter())
            if len(names) == n:
                return [str(x) for x in names]
        except Exception:
            continue
    return [f"f_{i}" for i in range(n)]


def plot_feature_importance(pipeline: Any, model_name: str, out_path: str,
                            top_k: int = 15) -> str | None:
    """Plot impurity-based importances of a fitted tree model; None otherwise."""
    model = pipeline.named_steps.get("model")
    if not hasattr(model, "feature_importances_"):
        return None
    importances = model.feature_importances_
    names = _feature_names(pipeline, len(importances))
    idx = np.argsort(importances)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(8, max(4, len(idx) * 0.35)))
    ax.barh([names[i] for i in idx][::-1], importances[idx][::-1], color="#ff7f0e")
    ax.set_xlabel("Impurity-based importance (fitted on development data)")
    ax.set_title(f"Top-{len(idx)} feature importances: {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_final_artefacts(final: dict[str, Any], leaderboard: list[dict[str, Any]],
                          fitted_pipeline: Any, output_dir: str) -> dict[str, str | None]:
    """Confusion matrix (holdout), model comparison (CV), feature importance."""
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    cm = final["confusion_matrix"]
    plot_confusion_matrix(np.array(cm["matrix"]), cm["labels"], cm_path,
                          f"Holdout confusion matrix: {final['model']}")
    cmp_path = os.path.join(output_dir, "model_comparison.png")
    plot_model_comparison(leaderboard, cmp_path)
    fi_path = plot_feature_importance(fitted_pipeline, final["model"],
                                      os.path.join(output_dir, "feature_importance.png"))
    return {"confusion_matrix": cm_path, "model_comparison": cmp_path,
            "feature_importance": fi_path}


# ── markdown report ───────────────────────────────────────────────────

def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {s}" for s in items) if items else "- None"


def write_markdown_report(
    out_path: str,
    ctx: Any,
    fingerprint: str,
    dataset_profile: dict[str, Any],
    plan: list[str],
    leaderboard: list[dict[str, Any]],
    selected: dict[str, Any],
    final: dict[str, Any],
    reflection: dict[str, Any],
    protocol: dict[str, Any],
) -> None:
    """Write the human-readable run report."""
    numeric = dataset_profile.get("feature_types", {}).get("numeric", [])
    categorical = dataset_profile.get("feature_types", {}).get("categorical", [])
    decisions = dataset_profile.get("plan_decisions", [])

    rows = "\n".join(
        f"| {m['model']} | {m.get('iteration', 1)} | {m['balanced_accuracy']:.3f} "
        f"± {m.get('balanced_accuracy_std', 0.0):.3f} | {m['f1_macro']:.3f} | {m['accuracy']:.3f} |"
        for m in leaderboard)
    per_class = "\n".join(
        f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
        for c, v in final.get("per_class", {}).items())
    ci = final.get("ci95", {})

    def fmt_ci(key: str) -> str:
        lo, hi = ci.get(key, [float("nan"), float("nan")])
        return f"[{lo:.3f}, {hi:.3f}]"

    md = f"""# Agentic Data Scientist — Run Report

**Run ID:** `{ctx.run_id}`
**Started (UTC):** {ctx.started_at}
**Dataset:** `{ctx.data_path}`
**Target:** `{ctx.target}`
**Seed:** {getattr(ctx, "seed", "n/a")}
**Fingerprint:** `{fingerprint}`

---

## 1. Evaluation protocol

| Item | Value |
|------|-------|
| Development rows (profiling, planning, model selection) | {protocol.get("n_dev")} |
| Holdout rows (final evaluation only) | {protocol.get("n_holdout")} |
| Stratified split | {protocol.get("stratified_split")} |
| Validation scheme | {protocol.get("validation_scheme")} |

The holdout was locked before profiling and scored once, after the final model had been
chosen. Every number in section 4 comes from cross-validation on development data.

## 2. Dataset profile (development data)

| Property | Value |
|----------|-------|
| Rows | {dataset_profile["shape"]["rows"]} |
| Columns | {dataset_profile["shape"]["cols"]} |
| Imbalance ratio | {dataset_profile.get("imbalance_ratio")} |
| Overall missing % | {dataset_profile.get("overall_missing_pct", "N/A")} |
| Numeric features | {len(numeric)} |
| Categorical features | {len(categorical)} |

### Observations
{_bullets(dataset_profile.get("notes", []))}

## 3. Plan and decisions

{chr(10).join(f"{i + 1}. `{t}`" for i, t in enumerate(plan))}

{chr(10).join(f"- **{d['step']}**: {d['reason']}" for d in decisions) if decisions else "- (none)"}

## 4. Model selection (cross-validation on development data)

| Model | Iteration | Balanced acc. (mean ± sd) | Macro F1 | Accuracy |
|-------|-----------|---------------------------|----------|----------|
{rows}

**Selected:** `{selected.get("model")}` (iteration {selected.get("iteration", 1)}), ranked by
cross-validated balanced accuracy with macro-F1 as tie-break.

## 5. Final holdout evaluation (used once)

| Metric | Score | 95% CI |
|--------|-------|--------|
| Accuracy | {final["accuracy"]:.3f} | |
| Balanced accuracy | {final["balanced_accuracy"]:.3f} | {fmt_ci("balanced_accuracy")} |
| Macro F1 | {final["f1_macro"]:.3f} | {fmt_ci("f1_macro")} |
| Macro precision | {final["precision_macro"]:.3f} | |
| Macro recall | {final["recall_macro"]:.3f} | |

Holdout size: {final["n"]} rows. Confidence intervals: {final.get("ci_method", "n/a")}.

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
{per_class}

## 6. Reflection (on cross-validated results)

**Status:** {reflection.get("status", "N/A")}
**Re-plan recommended:** {reflection.get("replan_recommended", False)}

### Issues
{_bullets(reflection.get("issues", []))}

### Suggestions
{_bullets(reflection.get("suggestions", []))}

## 7. Artefacts

`run_summary.json`, `metrics.json`, `plan.json`, `reflection.json`, `eda_summary.json`,
`decision_trace.json`, `confusion_matrix.png` (holdout), `model_comparison.png` (CV),
`feature_importance.png` (tree models only).
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
