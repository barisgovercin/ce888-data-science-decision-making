"""The concrete settings a plan resolves to before any model is trained."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RuntimeConfig:
    """
    Executable form of a plan.  Every field is consumed by the modelling
    tools; ``advisory`` lists plan steps that are recorded but not executed.
    """

    class_weight: str | None = None
    resampling: str | None = None            # None or "smote" (SMOTE / SMOTENC / SMOTEN)
    drop_columns: tuple[str, ...] = ()
    missing_indicator: bool = False
    high_cardinality_columns: tuple[str, ...] = ()
    feature_selection: bool = False
    regularise: bool = False
    skip_expensive: bool = False
    try_ensemble: bool = False
    repeated_cv: bool = False
    advisory: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
