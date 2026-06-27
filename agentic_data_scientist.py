"""
Agentic Data Scientist — Orchestrator.

Coordinates the full offline pipeline:

  load → profile → plan → preprocess → train → evaluate → reflect
                                          ↑                    ↓
                                          └──── re-plan ◄──────┘

Enhancements over the skeleton:
  • Reads plan steps and translates them into runtime flags
    (SMOTE, CV, ensemble, feature selection …)
  • Records the full decision trace for the report and demo
  • Supports multiple re-plan cycles with diminishing returns guard
  • Comprehensive logging at every decision point
"""

import os
import sys
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

# ── Force UTF-8 stdout/stderr on Windows ──────────────────────────────
# Prevents UnicodeEncodeError when logging characters like × or →
# under the default cp1252 encoding used by some Windows shells.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd
import numpy as np

from agents.planner import create_plan
from agents.reflector import reflect, should_replan, apply_replan_strategy
from agents.memory import JSONMemory
from tools.data_profiler import profile_dataset, infer_target_column, dataset_fingerprint
from tools.modelling import build_preprocessor, select_models, select_models_replan, train_models, build_ensemble
from tools.evaluation import evaluate_best, write_markdown_report, save_json


@dataclass
class RunContext:
    """Lightweight container for run metadata and parameters."""
    run_id: str
    started_at: str
    data_path: str
    target: str
    output_dir: str
    seed: int
    test_size: float
    max_replans: int


def now_iso() -> str:
    """Return current UTC time in ISO-8601 format."""
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


class AgenticDataScientist:
    """
    Offline Agentic Data Scientist (classification-focused).

    The agent autonomously:
      1. Profiles the dataset and extracts decision signals
      2. Creates a conditional plan based on dataset characteristics
      3. Builds preprocessing pipelines and selects models
      4. Trains, evaluates, and reflects on results
      5. Re-plans and re-runs if the reflector recommends it
      6. Persists all artefacts and updates memory for future runs
    """

    def __init__(self, memory_path: str = "agent_memory.json", verbose: bool = True):
        self.verbose = verbose
        self.memory = JSONMemory(memory_path)
        self.ctx: Optional[RunContext] = None
        self.state: Dict[str, Any] = {}
        self.decision_log: List[Dict[str, str]] = []

    # ── logging ───────────────────────────────────────────────────────

    def log(self, msg: str) -> None:
        """Print and record a timestamped log message."""
        if self.verbose:
            print(f"[AgenticDataScientist] {msg}")

    def record_decision(self, step: str, reason: str) -> None:
        """Append a decision to the trace (for the final report)."""
        entry = {"step": step, "reason": reason, "timestamp": now_iso()}
        self.decision_log.append(entry)
        self.log(f"DECISION — {step}: {reason}")

    # ── data loading ──────────────────────────────────────────────────

    @staticmethod
    def _detect_header(path: str, sep: str, na_values) -> bool:
        """
        Detect whether the first row is a header or data.

        Strategy: for each column, check whether the first row's value
        "matches" the type / pattern of the rest of the column.

          • If the rest is numeric and the first row can be parsed as
            numeric → first row is data (no header)
          • If the rest is short categorical strings and the first row
            is also a short string of the same style → first row is data
          • Headers typically contain longer, whitespace-free identifier
            strings while data contains varied values

        Returns True if a header is detected, False otherwise.
        """
        try:
            sample = pd.read_csv(
                path, sep=sep, na_values=na_values,
                header=None, nrows=50, skipinitialspace=True,
            )

            if sample.shape[0] < 3 or sample.shape[1] < 2:
                return True

            first_row = sample.iloc[0]
            rest = sample.iloc[1:]

            matches_data_type = 0          # first-row value looks like data
            looks_like_header = 0           # first-row value looks like an identifier

            for col in sample.columns:
                first_val = first_row[col]
                rest_col = rest[col].dropna()
                if rest_col.empty:
                    continue

                # Test 1: is the rest of the column numeric?
                rest_numeric_parsable = pd.to_numeric(
                    rest_col, errors="coerce"
                ).notna().mean() > 0.80

                # Test 2: can the first value be parsed as numeric?
                try:
                    float(first_val)
                    first_is_numeric = True
                except (ValueError, TypeError):
                    first_is_numeric = False

                # Rule A: column is numeric and first row is numeric → data
                if rest_numeric_parsable and first_is_numeric:
                    matches_data_type += 1
                    continue

                # Rule B: both column and first row are categorical strings,
                # and the first-row value appears in the rest → data
                if not rest_numeric_parsable and not first_is_numeric:
                    first_str = str(first_val).strip()
                    rest_strs = set(str(v).strip() for v in rest_col)
                    if first_str in rest_strs:
                        matches_data_type += 1
                        continue

                    # Heuristic: headers tend to be short identifier-like
                    # strings (no spaces, no punctuation).  If the first
                    # value has spaces or special chars, it's more likely
                    # to be data.
                    if any(ch in first_str for ch in " <>!@#$%&*()"):
                        matches_data_type += 1
                        continue

                    # Otherwise tentatively classify as header
                    looks_like_header += 1
                elif rest_numeric_parsable and not first_is_numeric:
                    # Column is numeric but first row is a string → clear header
                    looks_like_header += 1

            # Decision: if majority of columns look like data, no header
            total = matches_data_type + looks_like_header
            if total == 0:
                return True

            data_ratio = matches_data_type / total
            return data_ratio < 0.5  # if <50% look like data, assume header

        except Exception:
            return True  # default: assume header
        except Exception:
            return True  # default: assume header

    def load_data(self, path: str) -> pd.DataFrame:
        """
        Load CSV with automatic delimiter detection, header detection,
        and non-standard missing-value markers.

        Tries common delimiters (comma, semicolon, tab) and picks the
        one that produces the most columns. Also detects whether the
        first row is a header or data, and recognises common
        non-standard missing markers ('?', 'NA', 'N/A', 'none', etc.).
        """
        import csv

        self.log(f"Loading dataset: {path}")

        # Non-standard missing-value markers commonly seen in UCI / Kaggle
        NA_VALUES = [
            "?", "NA", "N/A", "n/a", "na", "NaN", "nan",
            "None", "none", "NONE", "NULL", "null", "-",
            "--", "?", "unknown", "Unknown", "UNKNOWN",
        ]

        # 1. Auto-detect delimiter
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                sample = f.read(8192)
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            detected_sep = dialect.delimiter
        except Exception:
            detected_sep = ","

        # 2. Detect whether first row is header
        has_header = self._detect_header(path, detected_sep, NA_VALUES)

        # 3. Load with proper settings
        header_arg = 0 if has_header else None
        df = pd.read_csv(
            path, sep=detected_sep, na_values=NA_VALUES,
            header=header_arg, skipinitialspace=True,
        )

        # 4. Sanity check: if only 1 column, the delimiter was probably wrong
        if df.shape[1] == 1:
            for sep in [";", "\t", "|", ","]:
                if sep == detected_sep:
                    continue
                df_try = pd.read_csv(
                    path, sep=sep, na_values=NA_VALUES,
                    header=header_arg, skipinitialspace=True,
                )
                if df_try.shape[1] > 1:
                    df = df_try
                    detected_sep = sep
                    break

        # 5. If no header detected, generate column names
        if not has_header:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]

        # 6. Clean column names (strip whitespace)
        df.columns = [str(c).strip() for c in df.columns]

        # 7. Strip whitespace from string values too
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].astype(str).str.strip()
            # Replace 'nan' strings (from stringified NaN) back to actual NaN
            df[col] = df[col].replace({"nan": np.nan, "": np.nan})

        # 8. Log everything
        self.log(
            f"Loaded {df.shape[0]} rows × {df.shape[1]} cols "
            f"(delimiter='{detected_sep}', header={'yes' if has_header else 'auto-generated'})"
        )
        self.record_decision(
            "load_data",
            f"Auto-detected: delimiter='{detected_sep}', "
            f"header={'present' if has_header else 'absent (generated col_0..col_N)'}, "
            f"NA markers={NA_VALUES[:5]}... "
            f"→ shape={df.shape[0]}×{df.shape[1]}",
        )

        if df.empty:
            raise ValueError("Dataset is empty.")
        return df

    # ── plan interpretation ───────────────────────────────────────────

    @staticmethod
    def _plan_flags(plan: List[str]) -> Dict[str, bool]:
        """
        Translate plan step names into boolean runtime flags.

        This bridges the planner's symbolic plan with concrete
        modelling/preprocessing behaviours.
        """
        steps = set(plan)
        return {
            "use_smote": "apply_smote_oversampling" in steps,
            "use_cv": "use_cross_validation" in steps,
            "try_ensemble": "try_ensemble" in steps,
            "apply_feature_selection": "apply_feature_selection" in steps,
            "apply_regularisation": "apply_regularisation" in steps,
        }

    # ── main run ──────────────────────────────────────────────────────

    def run(
        self,
        data_path: str,
        target: str,
        output_root: str = "outputs",
        seed: int = 42,
        test_size: float = 0.2,
        max_replans: int = 1,
    ) -> str:
        """
        Execute the full agentic pipeline.

        Returns the path to the output directory for this run.
        """
        # ── setup ─────────────────────────────────────────────────────
        run_id = (
            datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            + "_"
            + str(uuid.uuid4())[:8]
        )
        output_dir = os.path.join(output_root, run_id)
        os.makedirs(output_dir, exist_ok=True)

        self.ctx = RunContext(
            run_id=run_id,
            started_at=now_iso(),
            data_path=data_path,
            target=target,
            output_dir=output_dir,
            seed=seed,
            test_size=test_size,
            max_replans=max_replans,
        )
        self.state = {"replan_count": 0}
        self.decision_log = []

        # ── load ──────────────────────────────────────────────────────
        df = self.load_data(data_path)

        # ── target inference ──────────────────────────────────────────
        if target.strip().lower() == "auto":
            inferred = infer_target_column(df)
            if not inferred:
                raise ValueError(
                    "Could not infer target column. "
                    "Please provide --target <name>."
                )
            self.ctx.target = inferred

            # Log the scoring breakdown for transparency
            scoreboard = getattr(infer_target_column, "_last_scoreboard", [])
            top3 = scoreboard[:3]
            top3_str = ", ".join(
                f"{col}={score:.2f}" for col, score, _ in top3
            )
            self.record_decision(
                "infer_target",
                f"Automatically selected '{inferred}' as the target column. "
                f"Top-3 scores: [{top3_str}]",
            )
        else:
            self.record_decision(
                "set_target",
                f"Target column '{target}' provided by user.",
            )

        # ── profile ───────────────────────────────────────────────────
        profile = profile_dataset(df, self.ctx.target)
        fp = dataset_fingerprint(df, self.ctx.target)
        self.record_decision(
            "profile_dataset",
            f"Dataset profiled: {profile['shape']['rows']} rows, "
            f"{profile['shape']['cols']} cols, "
            f"classification={profile['is_classification']}, "
            f"imbalance_ratio={profile.get('imbalance_ratio')}",
        )

        # ── memory lookup ─────────────────────────────────────────────
        prev = self.memory.get_dataset_record(fp)
        if prev:
            self.record_decision(
                "memory_hit",
                f"Found previous run: best_model='{prev.get('best_model')}' "
                f"for fingerprint={fp}.",
            )

        # ── initial plan ──────────────────────────────────────────────
        plan = create_plan(profile, memory_hint=prev)
        self.log(f"Plan: {plan}")

        # Log each planner decision
        for d in profile.get("plan_decisions", []):
            self.record_decision(d["step"], d["reason"])

        # ── execution loop ────────────────────────────────────────────
        iteration = 0
        while True:
            iteration += 1
            self.log(f"=== Execution iteration {iteration} ===")

            # Translate plan steps into runtime flags
            flags = self._plan_flags(plan)
            self.record_decision(
                "plan_flags",
                f"Runtime flags: {flags}",
            )

            # Build preprocessor
            preprocessor = build_preprocessor(profile)

            # Select models — use different pool on replan iterations
            if iteration == 1:
                candidates = select_models(profile, seed=self.ctx.seed)
            else:
                candidates = select_models_replan(
                    profile,
                    seed=self.ctx.seed,
                    attempt=iteration - 1,
                )
                self.record_decision(
                    "replan_model_selection",
                    "Using alternative model pool with tuned hyperparameters.",
                )

            self.log(
                f"Candidate models: {[n for n, _ in candidates]}"
            )

            # Train all candidates
            results = train_models(
                df=df,
                target=self.ctx.target,
                preprocessor=preprocessor,
                candidates=candidates,
                seed=self.ctx.seed,
                test_size=self.ctx.test_size,
                output_dir=self.ctx.output_dir,
                verbose=self.verbose,
                use_smote=flags["use_smote"],
                use_cv=flags["use_cv"],
            )

            # Optionally build and evaluate an ensemble
            if flags["try_ensemble"]:
                ensemble_info = build_ensemble(results, top_k=3)
                if ensemble_info:
                    ens_name, ens_model = ensemble_info
                    self.log(f"Building ensemble: {ens_name}")
                    self.record_decision(
                        "try_ensemble",
                        f"Building {ens_name} from top-3 models.",
                    )
                    # Train ONLY the ensemble (not all models again)
                    ens_results = train_models(
                        df=df,
                        target=self.ctx.target,
                        preprocessor=preprocessor,
                        candidates=[(ens_name, ens_model)],
                        seed=self.ctx.seed,
                        test_size=self.ctx.test_size,
                        output_dir=self.ctx.output_dir,
                        verbose=self.verbose,
                        use_smote=flags["use_smote"],
                        use_cv=False,
                    )
                    # Merge ensemble result into main results
                    if ens_results["results"]:
                        results["results"].extend(ens_results["results"])
                        results["all_metrics"].extend(ens_results["all_metrics"])
                        # Re-sort and pick new best
                        results["results"].sort(
                            key=lambda r: (
                                r["metrics"]["balanced_accuracy"],
                                r["metrics"]["f1_macro"],
                            ),
                            reverse=True,
                        )
                        results["best"] = results["results"][0]
                        results["all_metrics"] = [
                            r["metrics"] for r in results["results"]
                        ]

            # Evaluate best model
            eval_payload = evaluate_best(
                results, output_dir=self.ctx.output_dir,
            )

            best = eval_payload["best_metrics"]
            self.record_decision(
                "best_model_selected",
                f"Best model: {best['model']} — "
                f"balanced_acc={best['balanced_accuracy']:.3f}, "
                f"f1_macro={best['f1_macro']:.3f}",
            )

            # Reflect
            reflection = reflect(
                dataset_profile=profile,
                evaluation=best,
                all_metrics=eval_payload["all_metrics"],
            )

            self.record_decision(
                "reflection",
                f"Status={reflection['status']}, "
                f"issues={len(reflection['issues'])}, "
                f"replan={reflection['replan_recommended']}",
            )

            # ── save artefacts ────────────────────────────────────────
            save_json(
                os.path.join(self.ctx.output_dir, "eda_summary.json"),
                profile,
            )
            save_json(
                os.path.join(self.ctx.output_dir, "plan.json"),
                {"plan": plan, "decisions": self.decision_log},
            )
            save_json(
                os.path.join(self.ctx.output_dir, "metrics.json"),
                eval_payload,
            )
            save_json(
                os.path.join(self.ctx.output_dir, "reflection.json"),
                reflection,
            )

            # Write markdown report
            write_markdown_report(
                out_path=os.path.join(self.ctx.output_dir, "report.md"),
                ctx=self.ctx,
                fingerprint=fp,
                dataset_profile=profile,
                plan=plan,
                eval_payload=eval_payload,
                reflection=reflection,
            )

            # ── update memory ─────────────────────────────────────────
            self.memory.upsert_dataset_record(fp, {
                "last_seen": now_iso(),
                "target": self.ctx.target,
                "shape": profile["shape"],
                "best_model": best["model"],
                "best_metrics": best,
            })

            # ── replan decision ───────────────────────────────────────
            if not should_replan(reflection):
                self.record_decision(
                    "finish",
                    "No re-plan needed. Pipeline complete.",
                )
                break

            if self.state["replan_count"] >= self.ctx.max_replans:
                self.record_decision(
                    "finish",
                    f"Re-plan suggested but max_replans "
                    f"({self.ctx.max_replans}) reached. Stopping.",
                )
                self.log("Replan suggested, but max_replans reached. Stopping.")
                break

            # Apply replan
            self.state["replan_count"] += 1
            self.log(
                f"Replanning attempt #{self.state['replan_count']}..."
            )
            self.record_decision(
                f"replan_{self.state['replan_count']}",
                reflection.get("replan_reason", "Reflector recommended re-plan."),
            )

            plan, profile = apply_replan_strategy(plan, profile, reflection)

        # ── save full decision trace ──────────────────────────────────
        save_json(
            os.path.join(self.ctx.output_dir, "decision_trace.json"),
            self.decision_log,
        )

        self.log(f"Done. Outputs saved to: {self.ctx.output_dir}")
        return self.ctx.output_dir