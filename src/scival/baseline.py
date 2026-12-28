"""Historical reference results, one JSON file each."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from .core.checks import check_result
from .core.errors import BaselineError, InputError, ScivalError
from .core.models import CalculationResult
from .core.results import Status, TestResult

SCHEMA_VERSION = 1


class BaselineStore:
    """Save and load baselines in ``directory``.

    Existing baselines are never overwritten. To replace one, delete its file deliberately
    or save under a new name.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def path(self, name: str) -> Path:
        """Return the file for ``name`` (letters, digits, ``.``, ``_`` and ``-``)."""
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name):
            raise InputError(f"invalid baseline name {name!r}")
        return self.directory / f"{name}.json"

    def save(
        self, name: str, result: CalculationResult, validations: Iterable[TestResult] = ()
    ) -> Path:
        """Store a valid result and a summary of the validations that support it.

        Refuses invalid results and validations that did not PASS. Without ``validations`` the
        baseline is stored with an empty ``validated_by`` list.
        """
        path = self.path(name)
        result = check_result(result)
        validations = list(validations)
        rejected = [f"{v.validator}: {v.status.value}" for v in validations if v.status is not Status.PASS]
        if rejected:
            raise BaselineError(f"baseline {name!r} not saved, validations did not pass: {rejected}")
        content = {
            "schema_version": SCHEMA_VERSION,
            "validated_by": [
                {"validator": v.validator, "message": v.message, "tolerances": v.tolerances}
                for v in validations
            ],
            "result": result.to_dict(),
        }
        text = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as file:  # "x" fails if the file exists
                file.write(text)
        except FileExistsError as exc:
            raise BaselineError(f"{path} already exists and is not overwritten") from exc
        except OSError as exc:
            raise BaselineError(f"cannot write {path}: {exc}") from exc
        return path

    def load(self, name: str) -> CalculationResult:
        """Load and check a baseline."""
        path = self.path(name)
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise BaselineError(f"baseline not found: {path}") from exc
        except (OSError, ValueError) as exc:
            raise BaselineError(f"baseline {path} is unreadable or corrupted: {exc}") from exc
        if not isinstance(content, dict) or "schema_version" not in content:
            raise BaselineError(f"{path} is not a baseline file")
        if content["schema_version"] != SCHEMA_VERSION:
            raise BaselineError(
                f"{path} has schema version {content['schema_version']!r}, "
                f"this SDK reads version {SCHEMA_VERSION}"
            )
        try:
            return check_result(CalculationResult.from_dict(content["result"]))
        except (ScivalError, KeyError, TypeError, ValueError) as exc:
            raise BaselineError(f"baseline {path} is corrupted: {exc}") from exc
