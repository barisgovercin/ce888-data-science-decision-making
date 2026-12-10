"""End-to-end smoke tests that run the CLI in a subprocess."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_MEMORY = ROOT / "agent_memory.json"


def _digest(path: Path) -> str:
    if not path.exists():
        return "<absent>"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "run_agent.py"), *args]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def test_smoke_run_creates_outputs_with_isolated_memory(tmp_path):
    out_root = tmp_path / "outputs"
    memory_path = tmp_path / "memory.json"
    before = _digest(REPO_MEMORY)

    res = _run_cli(
        "--data", "data/demo.csv",
        "--target", "auto",
        "--output_root", str(out_root),
        "--memory_path", str(memory_path),
        "--quiet",
    )

    assert res.returncode == 0, f"run_agent failed: {res.stderr}"
    run_dir = Path(res.stdout.strip().splitlines()[-1])
    assert run_dir.parent == out_root
    for name in ["report.md", "metrics.json", "reflection.json", "eda_summary.json"]:
        assert (run_dir / name).exists(), f"missing {name}"
    assert memory_path.exists(), "memory should be written to --memory_path"
    assert _digest(REPO_MEMORY) == before, "the repository memory file must not change"


def test_no_memory_flag_writes_no_memory_file(tmp_path):
    out_root = tmp_path / "outputs"
    res = subprocess.run(
        [sys.executable, str(ROOT / "run_agent.py"),
         "--data", str(ROOT / "data/demo.csv"), "--target", "auto",
         "--output_root", str(out_root), "--no_memory", "--quiet"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    assert not (tmp_path / "agent_memory.json").exists()
    assert not any(p.name.endswith(".json") and "memory" in p.name
                   for p in tmp_path.iterdir())


def test_fingerprint_is_stable_across_processes():
    code = (
        "import pandas as pd;"
        "from tools.data_profiler import dataset_fingerprint;"
        "df = pd.DataFrame({'a': [1, 2], 'label': [0, 1]});"
        "print(dataset_fingerprint(df, 'label'))"
    )
    outs = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        res = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                             capture_output=True, text=True, env=env)
        assert res.returncode == 0, res.stderr
        outs.add(res.stdout.strip())
    assert len(outs) == 1, f"fingerprint changed between processes: {outs}"
