"""
Aggregate a multi-seed experiment run into one row per dataset.

Example (after ``python scripts/run_experiments.py --seeds 0 1 2 3 4
--results_dir results/multiseed --work_dir outputs/experiments_multiseed``):

    python scripts/summarise_seeds.py --results_dir results/multiseed
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.experiments import summarise_seeds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise a multi-seed run.")
    parser.add_argument("--results_dir", default="results/multiseed")
    args = parser.parse_args()

    results = Path(args.results_dir)
    table = summarise_seeds(pd.read_csv(results / "summary.csv"))
    table.to_csv(results / "aggregate.csv", index=False, lineterminator="\n")
    cols = ["dataset", "n_ok", "target_correct", "holdout_f1_macro_mean",
            "holdout_f1_macro_std", "holdout_f1_macro_min", "holdout_f1_macro_max",
            "selected_models"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
