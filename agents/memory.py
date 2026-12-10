"""
Persistent Memory — JSON-backed agent memory.

Stores:
  • Dataset fingerprint → best model/metrics records
  • Run history (timestamped log of all past runs)
  • Notes (free-form agent observations)

Enhancements:
  • Full run history per fingerprint (not just last result)
  • Learning: tracks which models consistently win
  • Retrieval helper for planner hints
"""

import json
import os
import shutil
from typing import Any, Dict, List, Optional
from datetime import UTC, datetime


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class JSONMemory:
    """
    Lightweight persistent memory for the agent.

    Structure::

        {
          "datasets": {
            "<fingerprint>": {
              "current": { ... latest record ... },
              "history": [ ... all past records ... ],
              "model_wins": { "RandomForest": 3, "LR": 1, ... }
            }
          },
          "notes": [ {"ts": ..., "msg": ...}, ... ]
        }
    """

    def __init__(self, path: Optional[str] = "agent_memory.json"):
        """``path=None`` keeps memory in-process only (nothing is written)."""
        self.path = path
        self.data: Dict[str, Any] = {"datasets": {}, "notes": []}
        self._load()

    def _load(self) -> None:
        if self.path is None or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        except Exception:
            backup = self.path + ".bak"
            shutil.copy(self.path, backup)
            self.data = {
                "datasets": {},
                "notes": [{"ts": now_iso(), "msg": f"Memory reset; backup at {backup}"}],
            }

    def save(self) -> None:
        if self.path is None:
            return
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def get_dataset_record(self, fingerprint: str) -> Optional[Dict[str, Any]]:
        """Return the current (latest) record for a fingerprint, or None."""
        entry = self.data.get("datasets", {}).get(fingerprint)
        if entry is None:
            return None
        # Support both old flat format and new nested format
        if "current" in entry:
            return entry["current"]
        return entry

    def get_run_history(self, fingerprint: str) -> List[Dict[str, Any]]:
        """Return full run history for a fingerprint."""
        entry = self.data.get("datasets", {}).get(fingerprint, {})
        return entry.get("history", [])

    def get_model_wins(self, fingerprint: str) -> Dict[str, int]:
        """Return model win counts for a fingerprint."""
        entry = self.data.get("datasets", {}).get(fingerprint, {})
        return entry.get("model_wins", {})

    def upsert_dataset_record(self, fingerprint: str, record: Dict[str, Any]) -> None:
        """
        Update the record for a fingerprint.

        Maintains:
          - current: the latest record
          - history: list of all past records (max 20)
          - model_wins: counter of which model was best each run
        """
        datasets = self.data.setdefault("datasets", {})
        entry = datasets.setdefault(fingerprint, {
            "current": {},
            "history": [],
            "model_wins": {},
        })

        # Migrate old flat format if needed
        if "current" not in entry:
            old = dict(entry)
            entry.clear()
            entry["current"] = old
            entry["history"] = [old] if old else []
            entry["model_wins"] = {}

        entry["current"] = record

        # Append to history (keep last 20)
        history = entry.setdefault("history", [])
        history.append(record)
        if len(history) > 20:
            entry["history"] = history[-20:]

        # Track model wins
        best_model = record.get("best_model")
        if best_model:
            wins = entry.setdefault("model_wins", {})
            wins[best_model] = wins.get(best_model, 0) + 1

        self.save()

    def add_note(self, msg: str) -> None:
        """Add a free-form note to the memory."""
        self.data.setdefault("notes", []).append({"ts": now_iso(), "msg": msg})
        self.save()

    def get_best_model_hint(self, fingerprint: str) -> Optional[str]:
        """
        Return the model that has won most often for this fingerprint.
        Used by the planner to prioritise model selection.
        """
        wins = self.get_model_wins(fingerprint)
        if not wins:
            return None
        return max(wins, key=wins.get)

    def summary(self) -> Dict[str, Any]:
        """Return a quick overview of what's in memory."""
        datasets = self.data.get("datasets", {})
        return {
            "n_datasets": len(datasets),
            "fingerprints": list(datasets.keys()),
            "n_notes": len(self.data.get("notes", [])),
        }