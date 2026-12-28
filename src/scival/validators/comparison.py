"""Numerical comparison of two results, for environment migration and regression tests."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..core.checks import (
    DEFAULT_POSITION_TOLERANCE,
    check_allowed_differences,
    check_comparable,
    check_result,
    check_tolerance,
)
from ..core.errors import InputError, ResultError
from ..core.interfaces import Calculator, Validator
from ..core.models import CalculationResult
from ..core.results import Status, TestResult


def deviations(reference: CalculationResult, candidate: CalculationResult) -> dict[str, Any]:
    """Deviation metrics of two checked, comparable results in canonical units.

    With ``dF_i = F_i(candidate) - F_i(reference)`` for atom ``i`` (0-based):

    - ``energy_abs_deviation_eV``: ``|E(candidate) - E(reference)|``, total energy
    - ``force_deviation_vectors_eV_per_A``: ``dF_i``, shape (N, 3)
    - ``force_deviation_per_atom_eV_per_A``: Euclidean norms ``|dF_i|``
    - ``max_force_deviation_eV_per_A``: ``max_i |dF_i|``
    - ``max_force_deviation_atom_index`` and ``..._element``: the atom where it occurs, or the
      first of several; ``None`` if all forces are identical
    - ``force_rmse_eV_per_A``: ``sqrt(sum_i |dF_i|^2 / (3 N))``
    """
    with np.errstate(over="ignore", invalid="ignore"):
        energy = abs(candidate.energy - reference.energy)
        delta = candidate.forces - reference.forces
        norms = np.linalg.norm(delta, axis=1)
        rmse = float(np.sqrt(np.mean(delta**2)))
    if not np.isfinite([energy, rmse, *norms]).all():
        raise ResultError("deviations overflow double precision; check the magnitude of the results")
    worst = int(norms.argmax())
    located = norms[worst] > 0
    return {
        "energy_abs_deviation_eV": energy,
        "force_deviation_vectors_eV_per_A": delta.tolist(),
        "force_deviation_per_atom_eV_per_A": norms.tolist(),
        "max_force_deviation_eV_per_A": float(norms[worst]),
        "max_force_deviation_atom_index": worst if located else None,
        "max_force_deviation_element": reference.input.symbols[worst] if located else None,
        "force_rmse_eV_per_A": rmse,
    }


def judge(
    metrics: dict[str, Any], energy_tolerance: float, force_tolerance: float
) -> tuple[Status, str]:
    """Apply inclusive tolerances to the energy and the maximum atomic force deviation."""
    energy = metrics["energy_abs_deviation_eV"]
    force = metrics["max_force_deviation_eV_per_A"]
    problems = []
    if energy > energy_tolerance:
        problems.append(f"energy deviates by {energy:.3g} eV (tolerance {energy_tolerance:.3g})")
    if force > force_tolerance:
        problems.append(
            f"force on atom {metrics['max_force_deviation_atom_index']} "
            f"({metrics['max_force_deviation_element']}, 0-based index) deviates by "
            f"{force:.3g} eV/Å (tolerance {force_tolerance:.3g})"
        )
    if problems:
        return Status.FAIL, "; ".join(problems)
    return Status.PASS, f"within tolerance: energy {energy:.3g} eV, max force {force:.3g} eV/Å"


class NumericalComparison(Validator):
    """Compare a result with a reference (see ``deviations`` for the metrics).

    PASS if the energy deviation, the maximum atomic force deviation and, if a tolerance is
    given, the force RMSE are all ``<=`` their tolerances. Values are compared in float64
    without extra slack.

    By default nothing but the environment may differ, as migration tests require. For
    regression tests name the intended changes in ``allowed_differences``, for example
    ``["software_version"]``; see ``check_comparable``.

    Agreement shows that two results are consistent, not that either is correct.
    """

    name = "numerical_comparison"

    def __init__(
        self,
        *,
        energy_tolerance: float,
        force_tolerance: float,
        rmse_tolerance: float | None = None,
        allowed_differences: Iterable[str] = (),
        position_tolerance: float = DEFAULT_POSITION_TOLERANCE,
    ) -> None:
        self.energy_tolerance = check_tolerance("energy_tolerance", energy_tolerance)
        self.force_tolerance = check_tolerance("force_tolerance", force_tolerance)
        self.rmse_tolerance = (
            None if rmse_tolerance is None else check_tolerance("rmse_tolerance", rmse_tolerance)
        )
        self.allowed_differences = check_allowed_differences(allowed_differences)
        self.position_tolerance = check_tolerance("position_tolerance", position_tolerance)

    def precheck(self, inp, calculator, reference) -> None:
        """Require a reference."""
        if reference is None:
            raise InputError("numerical comparison needs a reference result")

    def validate(
        self,
        result: CalculationResult,
        *,
        calculator: Calculator | None = None,
        reference: CalculationResult | None = None,
    ) -> TestResult:
        """Compare ``result`` with ``reference``; no calculation is run."""
        self.precheck(result.input, calculator, reference)
        original_units = {
            "reference": [reference.energy_unit, reference.force_unit],
            "candidate": [result.energy_unit, result.force_unit],
        }
        reference, result = check_result(reference), check_result(result)
        differences = check_comparable(
            reference,
            result,
            allowed_differences=self.allowed_differences,
            position_tolerance=self.position_tolerance,
        )
        metrics = deviations(reference, result)
        status, message = judge(metrics, self.energy_tolerance, self.force_tolerance)
        tolerances = {
            "energy_eV": self.energy_tolerance,
            "max_force_eV_per_A": self.force_tolerance,
        }
        if self.rmse_tolerance is not None:
            tolerances["force_rmse_eV_per_A"] = self.rmse_tolerance
            rmse = metrics["force_rmse_eV_per_A"]
            if rmse > self.rmse_tolerance:
                text = f"force RMSE {rmse:.3g} eV/Å exceeds {self.rmse_tolerance:.3g}"
                message = text if status is Status.PASS else f"{message}; {text}"
                status = Status.FAIL
        return TestResult(
            validator=self.name,
            status=status,
            message=message,
            metrics=metrics,
            tolerances=tolerances,
            details={
                "permitted_differences": differences,
                "original_units": original_units,
                "reference_environment": reference.environment,
                "candidate_environment": result.environment,
            },
        )
