"""Tests for tools/experiments.py — the batch experiment runner."""

import json

import numpy as np
import pandas as pd

from tools.experiments import DATASETS, DatasetSpec, run_experiments, summarise_seeds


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


def test_summarise_seeds_aggregates_successful_runs_only():
    table = pd.DataFrame({
        "dataset": ["a", "a", "a", "b"],
        "seed": [0, 1, 2, 0],
        "status": ["ok", "ok", "failed", "ok"],
        "target_correct": [True, True, np.nan, False],
        "holdout_f1_macro": [0.8, 0.6, np.nan, 0.5],
        "holdout_balanced_accuracy": [0.9, 0.7, np.nan, 0.5],
        "selected_model": ["LR", "LR", np.nan, "RF"],
        "replans": [0, 1, np.nan, 0],
    })
    out = summarise_seeds(table).set_index("dataset")
    a, b = out.loc["a"], out.loc["b"]
    assert a["seeds"] == "0 1 2" and a["n_ok"] == 2 and a["target_correct"] == 2
    assert np.isclose(a["holdout_f1_macro_mean"], 0.7)
    assert np.isclose(a["holdout_f1_macro_std"], np.std([0.8, 0.6], ddof=1))
    assert (a["holdout_f1_macro_min"], a["holdout_f1_macro_max"]) == (0.6, 0.8)
    assert a["selected_models"] == "LR (2)" and a["replans"] == 1
    assert b["n_ok"] == 1 and b["target_correct"] == 0 and b["holdout_f1_macro_std"] == 0.0
