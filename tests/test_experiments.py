"""Tests for tools/experiments.py — the batch experiment runner."""

import json

import numpy as np
import pandas as pd

from tools.experiments import DATASETS, DatasetSpec, run_experiments


def _csv(path):
    rng = np.random.default_rng(1)
    y = rng.choice(["a", "b"], 150)
    pd.DataFrame({"f1": rng.normal(size=150) + (y == "b") * 2, "f2": rng.normal(size=150),
                  "label": y}).to_csv(path, index=False)
    return path


def test_registry_lists_the_ten_evaluation_datasets():
    assert len(DATASETS) == 10
    assert DATASETS["titanic"].expected_target == "Survived"


def test_run_experiments_writes_summaries_and_handles_missing_files(tmp_path):
    specs = {
        "toy": DatasetSpec("toy", str(_csv(tmp_path / "toy.csv")), "label"),
        "absent": DatasetSpec("absent", str(tmp_path / "nope.csv"), "y"),
    }
    table = run_experiments(["toy", "absent"], seeds=[0], results_dir=tmp_path / "results",
                            work_dir=tmp_path / "work", specs=specs)
    assert list(table["status"]) == ["ok", "missing_data"]
    ok = table.iloc[0]
    assert ok["target_correct"] and 0.0 <= ok["holdout_f1_macro"] <= 1.0
    assert ok["holdout_f1_ci_low"] <= ok["holdout_f1_macro"] <= ok["holdout_f1_ci_high"]

    csv = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert len(csv) == 2
    meta = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert meta["seeds"] == [0] and "environment" in meta and len(meta["rows"]) == 2
    run_dir = tmp_path / "results" / "runs" / "toy_seed0"
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "decision_trace.json").exists()
