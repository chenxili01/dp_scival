"""Structured validation outcomes."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

import numpy as np


class Status(str, Enum):
    """Outcome of one validation."""

    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"
    SKIP = "SKIP"
    INCONCLUSIVE = "INCONCLUSIVE"


def _json_value(value: Any) -> Any:
    """Convert to strict JSON; non-finite floats become strings such as ``"nan"``."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (np.generic, np.ndarray)):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_value(v) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


@dataclass
class TestResult:
    """Outcome of one validator on one test case.

    ``metrics`` are measured values and ``tolerances`` the limits applied to them; units are
    part of the key names. ``details`` holds diagnostics and provenance. For ERROR, ``stage``
    says where execution stopped and ``error_type`` names the exception.
    """

    __test__ = False  # not a pytest class

    validator: str
    status: Status
    message: str
    case: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    tolerances: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    stage: str = "validation"
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-compatible dictionary."""
        return _json_value(dict(vars(self)))

    def to_json(self, indent: int | None = 2) -> str:
        """Return the result as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=False)


def summarize(results: Iterable[TestResult]) -> dict[str, int]:
    """Count results per status; every status is present."""
    counts = Counter(r.status for r in results)
    return {status.value: counts[status] for status in Status}


def write_report(results: Iterable[TestResult], path: str | Path) -> None:
    """Write a JSON report with the status counts and all results."""
    results = list(results)
    report = {"summary": summarize(results), "results": [r.to_dict() for r in results]}
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")
