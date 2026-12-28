"""Translational invariance of energy and forces."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core.checks import check_comparable, check_result, check_tolerance, evaluate
from ..core.errors import InputError, NotApplicableError
from ..core.interfaces import Calculator, Validator
from ..core.models import CalculationResult
from ..core.results import TestResult
from .comparison import deviations, judge


class TranslationalInvariance(Validator):
    """Shift all atoms by ``translation`` (Å) and compare energy and forces with the original.

    Applies to models that should not depend on absolute position. Potentials with external
    position-dependent fields or positional restraints must declare
    ``Capabilities(translation_invariant=False)`` and are skipped. For periodic systems only
    the atoms move, not the cell. The metrics are those of ``deviations``.

    PASS shows invariance for this one translation, up to the tolerances.
    """

    name = "translational_invariance"

    def __init__(
        self,
        *,
        energy_tolerance: float,
        force_tolerance: float,
        translation: Sequence[float] = (1.3, -0.7, 2.1),
    ) -> None:
        self.energy_tolerance = check_tolerance("energy_tolerance", energy_tolerance)
        self.force_tolerance = check_tolerance("force_tolerance", force_tolerance)
        try:
            self.translation = np.array(translation, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError(f"translation must be three numbers: {exc}") from exc
        if (
            self.translation.shape != (3,)
            or not np.isfinite(self.translation).all()
            or not self.translation.any()
        ):
            raise InputError("translation must be a finite, nonzero vector of three components")

    def precheck(self, inp, calculator, reference) -> None:
        """Check that the method applies to the backend."""
        if calculator is None:
            raise NotApplicableError("translational invariance needs a calculator")
        if not calculator.capabilities.translation_invariant:
            raise NotApplicableError(
                f"{calculator.name} declares a dependence on absolute position"
            )

    def validate(
        self,
        result: CalculationResult,
        *,
        calculator: Calculator | None = None,
        reference: CalculationResult | None = None,
    ) -> TestResult:
        """Compare ``result`` with one calculation of the translated system."""
        self.precheck(result.input, calculator, reference)
        result = check_result(result)
        moved_positions = result.input.positions + self.translation
        applied = moved_positions - result.input.positions
        if np.abs(applied - self.translation).max() > 1e-6 * np.abs(self.translation).max():
            raise InputError("translation is lost to rounding at these coordinates")
        moved = evaluate(calculator, result.input.with_positions(moved_positions))
        # Same model and system apart from the shift, also when `result` was loaded from a file.
        check_comparable(result, moved, position_tolerance=2 * np.linalg.norm(self.translation))
        metrics = deviations(result, moved)
        status, message = judge(metrics, self.energy_tolerance, self.force_tolerance)
        return TestResult(
            validator=self.name,
            status=status,
            message=message,
            metrics=metrics,
            tolerances={
                "energy_eV": self.energy_tolerance,
                "max_force_eV_per_A": self.force_tolerance,
            },
            details={"translation_A": self.translation, "environment": moved.environment},
        )
