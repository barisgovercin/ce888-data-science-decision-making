"""
Leakage tests: the final holdout must not influence any decision.

Strategy: run the agent once normally and once with the holdout rows
corrupted (labels shuffled, features replaced by noise / unseen levels).
If anything before the final evaluation looked at the holdout, the plan,
the decision trace or the selected model would differ.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import agentic_data_scientist as ads
from agentic_data_scientist import AgenticDataScientist
from tools import protocol

N_ROWS = 1400
SEED = 7


def _write_csv(path: Path) -> Path:
    rng = np.random.default_rng(0)
    y = rng.choice(["no", "yes"], N_ROWS, p=[0.7, 0.3])
    pd.DataFrame({
        "x1": rng.normal(size=N_ROWS) + (y == "yes") * 0.8,
        "x2": rng.normal(size=N_ROWS),
        "colour": rng.choice(["red", "green", "blue"], N_ROWS),
        "outcome": y,
    }).to_csv(path, index=False)
    return path


def _run(csv: Path, out: Path, memory_path=None):
    agent = AgenticDataScientist(memory_path=memory_path, verbose=False)
    run_dir = Path(agent.run(str(csv), target="auto", output_root=str(out),
                             seed=SEED, max_replans=1))
    summary = json.loads((run_dir / "run_summary.json").read_text())
    return agent, run_dir, summary


def _trace_before_holdout(agent):
    trace = [(d["step"], d["reason"]) for d in agent.decision_log]
    cut = [s for s, _ in trace].index("final_holdout_evaluation")
    return trace[:cut]


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    return _write_csv(tmp_path_factory.mktemp("data") / "synthetic.csv")


@pytest.fixture(scope="module")
def memory_file(tmp_path_factory):
    return tmp_path_factory.mktemp("mem") / "memory.json"


@pytest.fixture(scope="module")
def base_run(csv_path, memory_file, tmp_path_factory):
    calls = []
    real_evaluate = protocol.LockedHoldout.evaluate

    def spy(self, *args, **kwargs):
        calls.append(1)
        return real_evaluate(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(protocol.LockedHoldout, "evaluate", spy)
        agent, run_dir, summary = _run(csv_path, tmp_path_factory.mktemp("out"), memory_file)
    return agent, run_dir, summary, calls


def test_replanning_path_is_exercised(base_run):
    _, _, summary, _ = base_run
    assert summary["replans"] >= 1, "the synthetic task should trigger a re-plan"


def test_holdout_contents_cannot_influence_any_decision(base_run, csv_path, tmp_path, monkeypatch):
    real_split = protocol.split_holdout

    def corrupted_split(df, target, test_size, seed):
        res = real_split(df, target, test_size, seed)
        rng = np.random.default_rng(123)
        h = res.holdout.copy()
        h[target] = rng.permutation(h[target].to_numpy())
        h["x1"] = rng.normal(100.0, 50.0, len(h))
        h["colour"] = "never_seen"
        res.holdout = h
        return res

    monkeypatch.setattr(ads.protocol, "split_holdout", corrupted_split)
    agent, _, summary = _run(csv_path, tmp_path / "out")
    base_agent, _, base_summary, _ = base_run

    # The memory hint of the base run is the only legitimate difference:
    # this run uses no memory, and the base run started from empty memory.
    assert _trace_before_holdout(agent) == _trace_before_holdout(base_agent)
    assert summary["selected_model"] == base_summary["selected_model"]
    assert summary["cv"] == base_summary["cv"]
    assert summary["holdout"]["f1_macro"] != base_summary["holdout"]["f1_macro"]


def test_holdout_is_evaluated_exactly_once_after_final_selection(base_run):
    agent, _, summary, calls = base_run
    assert len(calls) == 1
    assert summary["holdout_evaluations"] == 1
    steps = [d["step"] for d in agent.decision_log]
    holdout_at = steps.index("final_holdout_evaluation")
    assert holdout_at > steps.index("final_model_selected")
    decision_steps = [i for i, s in enumerate(steps)
                      if s.startswith(("reflection", "replan", "iteration_best", "try_ensemble"))]
    assert holdout_at > max(decision_steps)


def test_profile_is_computed_on_development_rows_only(base_run):
    _, run_dir, summary, _ = base_run
    eda = json.loads((run_dir / "eda_summary.json").read_text())
    assert eda["shape"]["rows"] == summary["n_dev"]
    assert summary["n_dev"] + summary["n_holdout"] == N_ROWS
    assert eda["data_scope"] == "development"


def test_same_seed_gives_identical_results_and_memory_is_cv_based(base_run, csv_path,
                                                                  memory_file, tmp_path):
    _, _, base_summary, _ = base_run
    agent, _, summary = _run(csv_path, tmp_path / "out", memory_file)
    assert summary["cv"] == base_summary["cv"]
    assert summary["holdout"] == base_summary["holdout"]
    # second run with the same memory file: the hint is recalled and is advisory
    steps = [d["step"] for d in agent.decision_log]
    assert "memory_hit" in steps
    record = json.loads(memory_file.read_text())["datasets"]
    current = next(iter(record.values()))["current"]
    assert current["selection_metrics"]["evaluation"] == "cross_validation"
