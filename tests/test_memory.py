"""Tests for agents/memory.py"""
import os
import json
import tempfile

import pytest

from agents.memory import JSONMemory


@pytest.fixture
def temp_memory_path():
    """Provide a temporary memory file path that's cleaned up after the test."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.remove(path)


def test_memory_empty_on_fresh_creation(temp_memory_path):
    os.remove(temp_memory_path)  # make sure file doesn't exist
    mem = JSONMemory(temp_memory_path)
    assert mem.get_dataset_record("nonexistent_fp") is None


def test_memory_stores_and_retrieves(temp_memory_path):
    mem = JSONMemory(temp_memory_path)
    record = {
        "best_model": "RandomForest",
        "best_metrics": {"accuracy": 0.85},
    }
    mem.upsert_dataset_record("fp_test", record)

    retrieved = mem.get_dataset_record("fp_test")
    assert retrieved["best_model"] == "RandomForest"
    assert retrieved["best_metrics"]["accuracy"] == 0.85


def test_memory_persists_across_instances(temp_memory_path):
    """Data should survive creating a new JSONMemory instance."""
    mem1 = JSONMemory(temp_memory_path)
    mem1.upsert_dataset_record("fp_1", {"best_model": "LR"})

    mem2 = JSONMemory(temp_memory_path)
    record = mem2.get_dataset_record("fp_1")
    assert record is not None
    assert record["best_model"] == "LR"


def test_memory_tracks_model_wins(temp_memory_path):
    """Multiple runs on same fingerprint should increment win counts."""
    mem = JSONMemory(temp_memory_path)
    mem.upsert_dataset_record("fp_x", {"best_model": "RandomForest"})
    mem.upsert_dataset_record("fp_x", {"best_model": "RandomForest"})
    mem.upsert_dataset_record("fp_x", {"best_model": "LogisticRegression"})

    wins = mem.get_model_wins("fp_x")
    assert wins["RandomForest"] == 2
    assert wins["LogisticRegression"] == 1


def test_memory_best_model_hint(temp_memory_path):
    """get_best_model_hint should return the most-winning model."""
    mem = JSONMemory(temp_memory_path)
    for _ in range(3):
        mem.upsert_dataset_record("fp_a", {"best_model": "RandomForest"})
    mem.upsert_dataset_record("fp_a", {"best_model": "LR"})

    assert mem.get_best_model_hint("fp_a") == "RandomForest"


def test_memory_hint_none_for_unknown(temp_memory_path):
    mem = JSONMemory(temp_memory_path)
    assert mem.get_best_model_hint("never_seen") is None


def test_memory_run_history(temp_memory_path):
    """All records should accumulate in history (up to the cap)."""
    mem = JSONMemory(temp_memory_path)
    for i in range(5):
        mem.upsert_dataset_record("fp_h", {"best_model": f"Model_{i}"})

    history = mem.get_run_history("fp_h")
    assert len(history) == 5


def test_memory_add_note_and_save(temp_memory_path):
    mem = JSONMemory(temp_memory_path)
    mem.add_note("Test note")

    # Reload and verify
    mem2 = JSONMemory(temp_memory_path)
    assert len(mem2.data.get("notes", [])) >= 1


def test_memory_summary(temp_memory_path):
    mem = JSONMemory(temp_memory_path)
    mem.upsert_dataset_record("fp_1", {"best_model": "LR"})
    mem.upsert_dataset_record("fp_2", {"best_model": "RF"})

    summary = mem.summary()
    assert summary["n_datasets"] == 2
    assert "fp_1" in summary["fingerprints"]
    assert "fp_2" in summary["fingerprints"]
