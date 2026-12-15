# Changelog

## 1.1.0 (December 2026): portfolio revision

### Evaluation protocol
- The holdout is split off before profiling and sealed in `LockedHoldout`; it is scored
  once, after the final model has been chosen. A second evaluation raises an error.
- Models are selected by cross-validated balanced accuracy on the development rows. The
  validation scheme depends on data size and never uses more folds than the smallest class.
- Reflection and re-planning use cross-validated metrics. The final model is the best
  across all iterations, refitted on the development rows.
- Holdout metrics come with percentile bootstrap 95 % confidence intervals, per-class
  precision, recall and F1, and a confusion matrix.
- New `tests/test_leakage.py`: corrupting the holdout must not change any decision.
- Robustness check on five further splits (seeds 0–4) in `results/multiseed/`, with
  `scripts/summarise_seeds.py` and `tools.experiments.summarise_seeds` to aggregate it.

### Planner and modelling
- Every plan step is registered as executable or advisory and resolved into a
  `RuntimeConfig`; unknown steps raise. Feature selection, regularisation, ID-like and
  mostly-missing column dropping, missing-value indicators, capped one-hot encoding,
  repeated CV and skipping expensive models now take effect.
- SMOTE, SMOTENC or SMOTEN (chosen by feature type) runs inside CV folds before encoding.
  It is a re-planning option used instead of class weights, not on top of them.
- HistGradientBoosting replaces GradientBoosting, partly because it supports
  `class_weight`. SVC no longer uses the deprecated `probability=True`.

### Reproducibility and portability
- Exact dependency pins (`requirements.txt`, `requirements-dev.txt`) and a
  `pyproject.toml` with pytest, coverage and ruff configuration; GitHub Actions workflow.
- The memory fingerprint uses SHA-256, so it is stable across processes. Memory is
  optional (`--no_memory`, `--memory_path`), and `agent_memory.json` is no longer tracked.
- `run_summary.json` for every run; `scripts/run_experiments.py` and
  `scripts/run_original_protocol.py` produce the results tables;
  `scripts/fetch_creditcard.py` downloads and verifies the credit card data.
- Fixes for pandas 3: string-dtype columns are now profiled, and the deprecated
  `infer_datetime_format` is gone. `datetime.utcnow` was replaced, the duplicated
  exception handling removed, and smoke tests use `sys.executable`.

### Privacy
- The author's registration number was removed from the READMEs, the slides and the
  PDF metadata, and masked in the opening seconds of the demo video.

## 1.0.0 (April 2026): coursework submission
- Commit `9df59d4`, as submitted for CE888.
