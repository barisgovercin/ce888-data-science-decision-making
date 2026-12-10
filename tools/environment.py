"""Record the software and hardware environment of a run."""

from __future__ import annotations

import hashlib
import platform
import sys
from importlib import metadata
from typing import Any

PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "imbalanced-learn", "matplotlib", "joblib")


def environment_info() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "packages": versions,
    }


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
