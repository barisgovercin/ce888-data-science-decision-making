"""
Re-run the ORIGINAL coursework protocol (commit 9df59d4) for comparison.

The original code ranks models, reflects and re-plans on the same holdout it
reports, so its numbers are optimistic.  This script reproduces them in the
pinned environment so the README can compare like with like.

Usage:
    git worktree add ../ce888-original 9df59d4
    python scripts/run_original_protocol.py --original_root ../ce888-original

Each run executes in a fresh temporary working directory, so the original
code's agent_memory.json never leaks between runs.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.experiments import DATASETS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--original_root", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_replans", type=int, default=1)
    parser.add_argument("--results_dir", default="results/original_protocol")
    args = parser.parse_args()

    original = Path(args.original_root).resolve()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.datasets:
        spec = DATASETS[name]
        data = (ROOT / spec.path).resolve()
        if not data.exists():
            rows.append({"dataset": name, "status": "missing_data"})
            continue
        with tempfile.TemporaryDirectory() as work:
            cmd = [sys.executable, str(original / "run_agent.py"), "--data", str(data),
                   "--target", "auto", "--output_root", str(Path(work) / "outputs"),
                   "--seed", str(args.seed), "--max_replans", str(args.max_replans), "--quiet"]
            start = time.perf_counter()
            res = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
            runtime = round(time.perf_counter() - start, 2)
            if res.returncode != 0:
                rows.append({"dataset": name, "status": "failed", "error": res.stderr[-500:]})
                continue
            run_dir = Path(res.stdout.strip().splitlines()[-1])
            metrics = json.loads((run_dir / "metrics.json").read_text())
            plan = json.loads((run_dir / "plan.json").read_text())
        best = metrics["best_metrics"]
        target = next((d["reason"].split("'")[1] for d in plan["decisions"]
                       if d["step"] == "infer_target"), None)
        rows.append({
            "dataset": name, "status": "ok", "seed": args.seed, "target": target,
            "target_correct": target == spec.expected_target,
            "best_model_reported": best["model"],
            "accuracy": best["accuracy"], "balanced_accuracy": best["balanced_accuracy"],
            "f1_macro": best["f1_macro"], "runtime_seconds": runtime,
            "note": "selected and reported on the same holdout (original protocol)",
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
