"""
Run the agent on the evaluation datasets and save machine-readable results.

Examples:
    python scripts/run_experiments.py                       # all datasets, seed 42
    python scripts/run_experiments.py --datasets titanic adult --seeds 0 1 2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.experiments import DATASETS, run_experiments  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch experiments for the agent.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--work_dir", default="outputs/experiments")
    parser.add_argument("--max_replans", type=int, default=1)
    parser.add_argument("--test_size", type=float, default=0.2)
    args = parser.parse_args()

    table = run_experiments(args.datasets, args.seeds, args.results_dir, args.work_dir,
                            max_replans=args.max_replans, test_size=args.test_size,
                            verbose=True)
    cols = ["dataset", "seed", "status", "selected_model", "cv_f1_macro",
            "holdout_f1_macro", "runtime_seconds"]
    print(table[[c for c in cols if c in table.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
