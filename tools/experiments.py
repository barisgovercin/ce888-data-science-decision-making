"""
Batch experiments over the evaluation datasets.

Each (dataset, seed) pair is a fresh agent run with ``--target auto`` and no
persistent memory, so runs are independent and repeatable.  Machine-readable
results are written to ``results/``:

* ``summary.csv`` / ``summary.json`` — one row per run;
* ``runs/<dataset>_seed<seed>/`` — the run's ``run_summary.json``,
  ``metrics.json`` and ``decision_trace.json``.
"""

from __future__ import annotations

import json
import shutil
import sys
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from agentic_data_scientist import AgenticDataScientist
from tools.environment import environment_info
from tools.evaluation import save_json


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: str
    expected_target: str


DATASETS: dict[str, DatasetSpec] = {s.name: s for s in [
    DatasetSpec("example", "data/example_dataset.csv", "label"),
    DatasetSpec("titanic", "data/titanic.csv", "Survived"),
    DatasetSpec("wine_quality_red", "data/winequality-red.csv", "quality"),
    DatasetSpec("bank_marketing", "data/bank-full.csv", "y"),
    DatasetSpec("adult", "data/adult.csv", "col_14"),
    DatasetSpec("mushroom", "data/mushroom.csv", "col_0"),
    DatasetSpec("credit_card_fraud", "data/creditcard.csv", "Class"),
    DatasetSpec("letter", "data/letter.csv", "col_0"),
    DatasetSpec("ionosphere", "data/ionosphere.csv", "col_34"),
    DatasetSpec("dry_bean", "data/drybean.csv", "Class"),
]}

COPIED_ARTEFACTS = ("run_summary.json", "metrics.json", "decision_trace.json")


def _row(spec: DatasetSpec, seed: int, summary: dict[str, Any]) -> dict[str, Any]:
    cv, hold = summary["cv"], summary["holdout"]
    return {
        "dataset": spec.name, "seed": seed, "status": "ok", "error": "",
        "rows": summary["n_rows_total"], "target": summary["target"],
        "expected_target": spec.expected_target,
        "target_correct": summary["target"] == spec.expected_target,
        "n_dev": summary["n_dev"], "n_holdout": summary["n_holdout"],
        "validation_scheme": summary["validation_scheme"],
        "iterations": summary["iterations"], "replans": summary["replans"],
        "selected_model": summary["selected_model"],
        "cv_balanced_accuracy": cv["balanced_accuracy"],
        "cv_balanced_accuracy_std": cv["balanced_accuracy_std"],
        "cv_f1_macro": cv["f1_macro"], "cv_f1_macro_std": cv["f1_macro_std"],
        "holdout_accuracy": hold["accuracy"],
        "holdout_balanced_accuracy": hold["balanced_accuracy"],
        "holdout_f1_macro": hold["f1_macro"],
        "holdout_f1_ci_low": hold["ci95"]["f1_macro"][0],
        "holdout_f1_ci_high": hold["ci95"]["f1_macro"][1],
        "runtime_seconds": summary["runtime_seconds"],
        "dataset_sha256": summary["dataset_sha256"],
    }


def _failed(spec: DatasetSpec, seed: int, status: str, error: str) -> dict[str, Any]:
    return {"dataset": spec.name, "seed": seed, "status": status, "error": error,
            "expected_target": spec.expected_target}


def run_experiments(
    names: list[str],
    seeds: list[int],
    results_dir: Path | str = "results",
    work_dir: Path | str = "outputs/experiments",
    max_replans: int = 1,
    test_size: float = 0.2,
    specs: dict[str, DatasetSpec] | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    specs = specs or DATASETS
    results_dir, work_dir = Path(results_dir), Path(work_dir)
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    started = datetime.now(UTC).replace(microsecond=0).isoformat()

    for name in names:
        spec = specs[name]
        for seed in seeds:
            if not Path(spec.path).exists():
                rows.append(_failed(spec, seed, "missing_data", f"{spec.path} not found"))
                continue
            if verbose:
                print(f"[experiments] {name} seed={seed}", flush=True)
            try:
                agent = AgenticDataScientist(memory_path=None, verbose=False)
                run_dir = Path(agent.run(spec.path, target="auto",
                                         output_root=str(work_dir / name / f"seed{seed}"),
                                         seed=seed, test_size=test_size,
                                         max_replans=max_replans))
            except Exception as exc:  # record and continue with the next run
                rows.append(_failed(spec, seed, "failed", f"{type(exc).__name__}: {exc}"))
                if verbose:
                    traceback.print_exc()
                continue
            dest = results_dir / "runs" / f"{name}_seed{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            for artefact in COPIED_ARTEFACTS:
                shutil.copy(run_dir / artefact, dest / artefact)
            summary = json.loads((run_dir / "run_summary.json").read_text())
            rows.append(_row(spec, seed, summary))

    table = pd.DataFrame(rows)
    table.to_csv(results_dir / "summary.csv", index=False)
    save_json(str(results_dir / "summary.json"), {
        "started_utc": started,
        "finished_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": " ".join(sys.argv),
        "datasets": names, "seeds": seeds, "max_replans": max_replans, "test_size": test_size,
        "protocol": "stratified holdout locked before profiling; model selection by "
                    "cross-validation on development data; holdout evaluated once",
        "environment": environment_info(),
        "rows": table.where(pd.notna(table), None).to_dict(orient="records"),
    })
    return table


def summarise_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a multi-seed ``summary.csv`` into one row per dataset.

    Only successful runs enter the statistics; ``n_ok`` says how many there
    were.  ``*_std`` is the sample standard deviation across seeds (0 for a
    single run).  Each seed draws its own holdout, so the spread reflects both
    the split and the agent's choices.
    """
    rows = []
    for name, group in table.groupby("dataset", sort=False):
        runs = group[group["status"] == "ok"]
        f1 = runs["holdout_f1_macro"].astype(float)
        bal = runs["holdout_balanced_accuracy"].astype(float)
        models = runs["selected_model"].value_counts()
        rows.append({
            "dataset": name,
            "seeds": " ".join(str(s) for s in group["seed"]),
            "n_ok": len(runs),
            "target_correct": int(sum(str(v) == "True" for v in runs["target_correct"])),
            "holdout_f1_macro_mean": f1.mean(),
            "holdout_f1_macro_std": f1.std(ddof=1) if len(f1) > 1 else 0.0,
            "holdout_f1_macro_min": f1.min(),
            "holdout_f1_macro_max": f1.max(),
            "holdout_balanced_accuracy_mean": bal.mean(),
            "holdout_balanced_accuracy_std": bal.std(ddof=1) if len(bal) > 1 else 0.0,
            "selected_models": "; ".join(f"{m} ({c})" for m, c in models.items()),
            "replans": int(runs["replans"].sum()),
        })
    return pd.DataFrame(rows)
