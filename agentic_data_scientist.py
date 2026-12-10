"""
Agentic Data Scientist — Orchestrator.

  load → infer target → split (holdout locked) → profile (development rows)
       → plan → [config → candidates → cross-validation → reflect → re-plan?]*
       → select best across iterations (CV) → refit on development rows
       → evaluate the holdout once → report and memory

Every decision before the final evaluation uses development data only;
``tests/test_leakage.py`` checks this by corrupting the holdout and
asserting that the decision trace does not change.
"""

import io
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

# ── Force UTF-8 stdout/stderr on Windows ──────────────────────────────
# Prevents UnicodeEncodeError when logging characters like × or →
# under the default cp1252 encoding used by some Windows shells.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    for _stream in (sys.stdout, sys.stderr):
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")

import time

import numpy as np
import pandas as pd

from agents.memory import JSONMemory
from agents.plan_actions import plan_to_config
from agents.planner import create_plan
from agents.reflector import apply_replan_strategy, reflect, should_replan
from tools import protocol
from tools.data_profiler import dataset_fingerprint, infer_target_column, profile_dataset
from tools.environment import environment_info, file_sha256
from tools.evaluation import save_json, write_final_artefacts, write_markdown_report
from tools.modelling import build_ensemble, evaluate_candidates, select_models, select_models_replan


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
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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

    def __init__(self, memory_path: str | None = "agent_memory.json", verbose: bool = True):
        self.verbose = verbose
        self.memory = JSONMemory(memory_path)
        self.ctx: RunContext | None = None
        self.state: dict[str, Any] = {}
        self.decision_log: list[dict[str, str]] = []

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
            with open(path, encoding="utf-8", errors="replace") as f:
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
        for col in df.select_dtypes(include=["object", "str"]).columns:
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
        """Execute the full agentic pipeline; return the run's output directory."""
        t0 = time.perf_counter()
        run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8]
        output_dir = os.path.join(output_root, run_id)
        os.makedirs(output_dir, exist_ok=True)
        self.ctx = RunContext(run_id=run_id, started_at=now_iso(), data_path=data_path,
                              target=target, output_dir=output_dir, seed=seed,
                              test_size=test_size, max_replans=max_replans)
        self.state = {"replan_count": 0}
        self.decision_log = []

        # ── sense: load, infer target (schema decision on the full file) ──
        df = self.load_data(data_path)
        target_inferred = target.strip().lower() == "auto"
        if target_inferred:
            inferred = infer_target_column(df)
            if not inferred:
                raise ValueError("Could not infer target column. Please provide --target <name>.")
            self.ctx.target = inferred
            scoreboard = getattr(infer_target_column, "_last_scoreboard", [])
            top3 = ", ".join(f"{c}={sc:.2f}" for c, sc, _ in scoreboard[:3])
            self.record_decision(
                "infer_target",
                f"Selected '{inferred}' as the target column (structural column statistics "
                f"only; no model fitted). Top-3 scores: [{top3}]")
        else:
            self.record_decision("set_target", f"Target column '{target}' provided by user.")
        tgt = self.ctx.target

        # ── split first: the holdout is locked until the very end ─────────
        split = protocol.split_holdout(df, tgt, test_size=test_size, seed=seed)
        dev = split.dev
        holdout = protocol.LockedHoldout(split.holdout.drop(columns=[tgt]), split.holdout[tgt])
        dropped = (f" {split.n_dropped_missing_target} rows without a target were dropped."
                   if split.n_dropped_missing_target else "")
        self.record_decision(
            "split_holdout",
            f"{len(dev)} development rows / {holdout.n_rows} holdout rows "
            f"({'stratified' if split.stratified else 'random, not stratified'}, "
            f"test_size={test_size}, seed={seed}). The holdout is locked until the final "
            f"evaluation.{dropped}")

        # ── profile development data only ────────────────────────────────
        profile = profile_dataset(dev, tgt)
        profile["data_scope"] = "development"
        fp = dataset_fingerprint(df, tgt)
        self.record_decision(
            "profile_dataset",
            f"Development data profiled: {profile['shape']['rows']} rows, "
            f"{profile['shape']['cols']} cols, classification={profile['is_classification']}, "
            f"imbalance_ratio={profile.get('imbalance_ratio')}")

        prev = self.memory.get_dataset_record(fp)
        if prev:
            self.record_decision(
                "memory_hit",
                f"Found previous run: best_model='{prev.get('best_model')}' "
                f"(selected by cross-validation) for fingerprint={fp}.")

        plan = create_plan(profile, memory_hint=prev)
        for d in profile.get("plan_decisions", []):
            self.record_decision(d["step"], d["reason"])

        X_dev, y_dev = dev.drop(columns=[tgt]), dev[tgt]
        leaderboard: list[dict[str, Any]] = []
        reflections: list[dict[str, Any]] = []
        validation_scheme = ""
        iteration = 0

        # ── plan → act → reflect loop (development data only) ────────────
        while True:
            iteration += 1
            self.log(f"=== Execution iteration {iteration} ===")
            config = plan_to_config(plan, profile)
            active = {k: v for k, v in config.as_dict().items() if v not in (None, False, ())}
            self.record_decision("runtime_config", f"Iteration {iteration} executes: {active}")

            cv = protocol.choose_cv(y_dev, seed=seed, repeated=config.repeated_cv)
            if cv.description != validation_scheme:
                validation_scheme = cv.description
                self.record_decision("validation_scheme",
                                     f"Model ranking uses {cv.description} on development data.")

            if iteration == 1:
                candidates = select_models(profile, seed=seed, config=config)
            else:
                candidates = select_models_replan(profile, seed=seed, attempt=iteration - 1,
                                                  config=config)
                self.record_decision("replan_model_selection",
                                     "Using the alternative model pool for re-planning.")
            self.log(f"Candidate models: {[n for n, _ in candidates]}")

            payload = evaluate_candidates(candidates, X_dev, y_dev, cv, profile, config,
                                          seed=seed, verbose=self.verbose)
            for note in payload["notes"]:
                self.record_decision("resampling", note)
            for failure in payload["failures"]:
                self.record_decision("candidate_failed", f"{failure['name']}: {failure['error']}")

            if config.try_ensemble:
                ensemble = build_ensemble(payload, top_k=3)
                if ensemble:
                    self.record_decision(
                        "try_ensemble",
                        f"Building {ensemble[0]} from the top cross-validated models: "
                        f"{[n for n, _ in ensemble[1].estimators]}.")
                    ens = evaluate_candidates([ensemble], X_dev, y_dev, cv, profile,
                                              payload["config"], seed=seed, verbose=self.verbose)
                    payload["results"].extend(ens["results"])
                    payload["results"].sort(key=lambda r: (r["metrics"]["balanced_accuracy"],
                                                           r["metrics"]["f1_macro"]), reverse=True)

            for r in payload["results"]:
                r["iteration"] = iteration
                r["metrics"]["iteration"] = iteration
            leaderboard.extend(payload["results"])

            best = payload["results"][0]["metrics"]
            self.record_decision(
                "iteration_best",
                f"Iteration {iteration}: {best['model']} — CV balanced_acc="
                f"{best['balanced_accuracy']:.3f}±{best['balanced_accuracy_std']:.3f}, "
                f"f1_macro={best['f1_macro']:.3f}")

            reflection = reflect(dataset_profile=profile, evaluation=best,
                                 all_metrics=[r["metrics"] for r in payload["results"]])
            reflection["iteration"] = iteration
            reflections.append(reflection)
            self.record_decision(
                "reflection",
                f"Status={reflection['status']}, issues={len(reflection['issues'])}, "
                f"replan={reflection['replan_recommended']}")

            if not should_replan(reflection):
                self.record_decision("stop_iterating", "No re-plan needed.")
                break
            if self.state["replan_count"] >= max_replans:
                self.record_decision(
                    "stop_iterating",
                    f"Re-plan suggested but max_replans ({max_replans}) reached.")
                break
            self.state["replan_count"] += 1
            self.record_decision(f"replan_{self.state['replan_count']}",
                                 reflection.get("replan_reason", "Reflector recommended re-plan."))
            plan, profile = apply_replan_strategy(plan, profile, reflection)
            for d in profile.get("plan_decisions", [])[-3:]:
                if d["reason"].startswith(f"Replan #{self.state['replan_count']}"):
                    self.record_decision(d["step"], d["reason"])

        # ── final selection across all iterations (CV only) ──────────────
        leaderboard.sort(key=lambda r: (r["metrics"]["balanced_accuracy"],
                                        r["metrics"]["f1_macro"]), reverse=True)
        chosen = leaderboard[0]
        cm = chosen["metrics"]
        self.record_decision(
            "final_model_selected",
            f"{chosen['name']} (iteration {chosen['iteration']}) chosen across all iterations "
            f"by CV balanced accuracy ({cm['balanced_accuracy']:.3f}, macro-F1 "
            f"{cm['f1_macro']:.3f}) on development data.")
        if prev and prev.get("best_model"):
            agree = "agrees" if prev["best_model"] == chosen["name"] else "differs"
            self.record_decision("memory_hint_check",
                                 f"Advisory memory hint '{prev['best_model']}' {agree} with "
                                 f"this run's CV winner.")

        # ── refit on all development rows, evaluate the holdout once ─────
        fitted = chosen["factory"]()
        fitted.fit(X_dev, y_dev)
        final = holdout.evaluate(fitted, model_name=chosen["name"], seed=seed)
        lo, hi = final["ci95"]["f1_macro"]
        self.record_decision(
            "final_holdout_evaluation",
            f"Holdout evaluated once ({final['n']} rows): f1_macro={final['f1_macro']:.3f} "
            f"(95% CI {lo:.3f}–{hi:.3f}), balanced_acc={final['balanced_accuracy']:.3f}.")

        self._write_artefacts(
            df=df, fp=fp, profile=profile, plan=plan, leaderboard=leaderboard, chosen=chosen,
            final=final, fitted=fitted, reflections=reflections, split=split,
            holdout=holdout, validation_scheme=validation_scheme, iterations=iteration,
            target_inferred=target_inferred, runtime=time.perf_counter() - t0,
        )
        self.memory.upsert_dataset_record(fp, {
            "last_seen": now_iso(),
            "target": tgt,
            "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
            "best_model": chosen["name"],
            "selection_metrics": _public_metrics(cm),
            "final_holdout_metrics": {k: final[k] for k in ("accuracy", "balanced_accuracy",
                                                            "f1_macro", "n")},
            "note": "best_model was chosen by cross-validation on development data; "
                    "holdout metrics are stored for reference and never used for planning.",
        })
        self.log(f"Done. Outputs saved to: {output_dir}")
        return output_dir

    # ── artefacts ─────────────────────────────────────────────────────

    def _write_artefacts(self, *, df, fp, profile, plan, leaderboard, chosen, final, fitted,
                         reflections, split, holdout, validation_scheme, iterations,
                         target_inferred, runtime) -> None:
        ctx = self.ctx
        assert ctx is not None, "run() sets the context before writing artefacts"
        out = ctx.output_dir
        board = [_public_metrics(r["metrics"]) for r in leaderboard]
        protocol_info = {
            "n_rows_total": int(df.shape[0]),
            "n_dev": int(len(split.dev)),
            "n_holdout": int(holdout.n_rows),
            "n_dropped_missing_target": split.n_dropped_missing_target,
            "stratified_split": split.stratified,
            "validation_scheme": validation_scheme,
            "selection_metric": "cross-validated balanced accuracy (tie-break: macro-F1)",
        }
        save_json(os.path.join(out, "eda_summary.json"), profile)
        save_json(os.path.join(out, "plan.json"), {"plan": plan, "decisions": self.decision_log})
        save_json(os.path.join(out, "metrics.json"), {
            "protocol": protocol_info,
            "selection": {"leaderboard": board, "selected_model": chosen["name"],
                          "selected_iteration": chosen["iteration"]},
            "final_holdout": final,
        })
        save_json(os.path.join(out, "reflection.json"),
                  {"final": reflections[-1], "history": reflections})
        paths = write_final_artefacts(final, board, fitted, out)
        write_markdown_report(
            out_path=os.path.join(out, "report.md"), ctx=ctx, fingerprint=fp,
            dataset_profile=profile, plan=plan, leaderboard=board,
            selected={"model": chosen["name"], "iteration": chosen["iteration"]},
            final=final, reflection=reflections[-1], protocol=protocol_info)
        holdout_keys = ("accuracy", "balanced_accuracy", "f1_macro", "precision_macro",
                        "recall_macro", "n", "ci95", "per_class")
        save_json(os.path.join(out, "run_summary.json"), {
            "run_id": ctx.run_id,
            "dataset": ctx.data_path,
            "dataset_sha256": file_sha256(ctx.data_path),
            "target": ctx.target,
            "target_inferred": target_inferred,
            "seed": ctx.seed,
            "test_size": ctx.test_size,
            "max_replans": ctx.max_replans,
            **protocol_info,
            "iterations": iterations,
            "replans": self.state["replan_count"],
            "selected_model": chosen["name"],
            "selected_iteration": chosen["iteration"],
            "cv": {k: chosen["metrics"][k] for k in (
                "balanced_accuracy", "balanced_accuracy_std", "f1_macro", "f1_macro_std",
                "accuracy", "n_folds")},
            "holdout": {k: final[k] for k in holdout_keys},
            "holdout_evaluations": holdout.n_evaluations,
            "runtime_seconds": round(runtime, 2),
            "artefacts": {k: (os.path.basename(v) if v else None) for k, v in paths.items()},
            "environment": environment_info(),
        })
        save_json(os.path.join(out, "decision_trace.json"), self.decision_log)


def _public_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Metrics without timing noise, for JSON artefacts and memory."""
    return {k: v for k, v in metrics.items() if k != "fit_seconds"}
