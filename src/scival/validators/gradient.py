"""Energy-force consistency by central finite differences."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..core.checks import check_comparable, check_result, check_tolerance, evaluate
from ..core.errors import InputError, NotApplicableError
from ..core.interfaces import Calculator, Validator
from ..core.models import CalculationInput, CalculationResult
from ..core.results import Status, TestResult


class EnergyForceConsistency(Validator):
    """Check that forces equal the negative gradient of the energy.

    Applies to differentiable, conservative potentials whose forces are not themselves finite
    differences; other backends must say so in their ``Capabilities`` and are skipped.

    The gradient is ``D(h) = [E(x + h) - E(x - h)] / 2h`` for every coordinate. Its
    uncertainty is estimated, not assumed, from three contributions:

    - truncation: ``4/3 |D(h) - D(h/2)|``, as the leading error is proportional to ``h^2``
    - energy noise: ``energy_noise / h``
    - slope discontinuity: half of ``2 S(h/2)/(h/2) - S(h)/h`` with
      ``S(h) = E(x + h) + E(x - h) - 2 E(x)``; it vanishes for smooth functions and equals
      half the slope jump at a kink, which central differences alone would average away

    ``r`` is the largest ``|F_i + D_i|`` over atoms and ``u`` the largest uncertainty norm.
    PASS if ``r + u <= force_tolerance``, FAIL if ``r - u > force_tolerance``, otherwise
    INCONCLUSIVE. The cost is ``12 N + 1`` calculations.

    ``step`` is in Å. ``energy_noise`` (eV) is the numerical noise of one energy; the default
    is four units of round-off of the total energy. Set it for backends with looser
    convergence or single precision. ``diagnostic_steps`` repeats the analysis at other steps
    and reports it in ``details``; this never influences the status.
    """

    name = "energy_force_consistency"

    def __init__(
        self,
        *,
        force_tolerance: float,
        step: float = 1e-3,
        energy_noise: float | None = None,
        diagnostic_steps: Iterable[float] = (),
    ) -> None:
        self.force_tolerance = check_tolerance("force_tolerance", force_tolerance)
        self.step = check_tolerance("step", step)
        self.energy_noise = (
            None if energy_noise is None else check_tolerance("energy_noise", energy_noise)
        )
        self.diagnostic_steps = [check_tolerance("diagnostic step", s) for s in diagnostic_steps]
        if 0.0 in (self.step, *self.diagnostic_steps):
            raise InputError("finite difference steps must be positive")

    def precheck(self, inp, calculator, reference) -> None:
        """Check that the method applies to the backend."""
        if calculator is None:
            raise NotApplicableError("finite differences need a calculator for displaced structures")
        if not calculator.capabilities.differentiable_conservative:
            raise NotApplicableError(
                f"{calculator.name} does not declare a differentiable conservative potential"
            )
        if calculator.capabilities.finite_difference_forces:
            raise NotApplicableError(
                f"{calculator.name} obtains forces by finite differences; "
                "checking them the same way would be circular"
            )

    def validate(
        self,
        result: CalculationResult,
        *,
        calculator: Calculator | None = None,
        reference: CalculationResult | None = None,
    ) -> TestResult:
        """Compare the forces in ``result`` with numerical gradients from ``calculator``."""
        self.precheck(result.input, calculator, reference)
        result = check_result(result)
        base = evaluate(calculator, result.input)
        # A stored result must come from the same model as the displaced energies.
        check_comparable(result, base)

        analysis = self._analyse(calculator, base, result.forces, self.step)
        residual, uncertainty = analysis["max_residual"], analysis["uncertainty"]
        atom = analysis["atom"]
        element = result.input.symbols[atom]
        where = f"atom {atom} ({element}, 0-based index)"
        numbers = (
            f"max |F + dE/dx| is {residual:.3g} ± {uncertainty:.2g} eV/Å on {where}, "
            f"tolerance {self.force_tolerance:.3g}"
        )
        if residual + uncertainty <= self.force_tolerance:
            status, message = Status.PASS, numbers
        elif residual - uncertainty > self.force_tolerance:
            status, message = Status.FAIL, f"forces are not the negative energy gradient: {numbers}"
        else:
            status = Status.INCONCLUSIVE
            message = (
                f"numerical gradient is not reliable enough to decide: {numbers}; largest error "
                f"source: {analysis['dominant_error']}. Review the step size, the energy "
                "convergence and the smoothness of the potential"
            )
        details: dict[str, Any] = {
            "step_A": self.step,
            "energy_noise_eV": analysis["energy_noise"],
            "error_estimates_eV_per_A": analysis["errors"],
            "numerical_gradient_eV_per_A": analysis["gradient"],
            "environment": base.environment,
        }
        if self.diagnostic_steps:
            details["step_scan"] = [
                {
                    "step_A": step,
                    "max_residual_eV_per_A": scan["max_residual"],
                    "uncertainty_eV_per_A": scan["uncertainty"],
                }
                for step in self.diagnostic_steps
                for scan in [self._analyse(calculator, base, result.forces, step)]
            ]
        return TestResult(
            validator=self.name,
            status=status,
            message=message,
            metrics={
                "max_residual_eV_per_A": residual,
                "max_residual_atom_index": atom,
                "max_residual_element": element,
                "gradient_uncertainty_eV_per_A": uncertainty,
                "residual_per_atom_eV_per_A": analysis["residuals"],
            },
            tolerances={"max_residual_eV_per_A": self.force_tolerance},
            details=details,
        )

    def _analyse(
        self, calculator: Calculator, base: CalculationResult, forces: np.ndarray, step: float
    ) -> dict[str, Any]:
        d_full, s_full, e_full = _differences(calculator, base, step)
        d_half, s_half, e_half = _differences(calculator, base, step / 2)
        noise = self.energy_noise
        if noise is None:
            noise = 4 * np.finfo(float).eps * max(abs(base.energy), e_full, e_half)
        with np.errstate(over="ignore", invalid="ignore"):
            components = {
                "truncation": 4 / 3 * np.abs(d_full - d_half),
                "energy_noise": np.full_like(d_full, noise / step),
                "slope_discontinuity": np.abs(2 * s_half - s_full) / 2,
            }
            errors = {k: float(np.linalg.norm(v, axis=1).max()) for k, v in components.items()}
            uncertainty = float(np.linalg.norm(sum(components.values()), axis=1).max())
            residuals = np.linalg.norm(forces + d_full, axis=1)
        if np.isnan(uncertainty):  # overflow: nothing can be concluded
            uncertainty = float("inf")
        atom = int(np.argmax(np.nan_to_num(residuals)))
        return {
            "gradient": d_full,
            "residuals": residuals,
            "max_residual": float(residuals[atom]),
            "atom": atom,
            "uncertainty": uncertainty,
            "errors": errors,
            "dominant_error": max(errors, key=errors.get),
            "energy_noise": float(noise),
        }


def _differences(
    calculator: Calculator, base: CalculationResult, step: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return first differences, second differences divided by the step, and max ``|E|``."""
    inp: CalculationInput = base.input
    first, second = np.empty(inp.positions.shape), np.empty(inp.positions.shape)
    largest = 0.0
    for index in np.ndindex(inp.positions.shape):
        energies, coordinates = [], []
        for sign in (1, -1):
            positions = inp.positions.copy()
            positions[index] += sign * step
            coordinates.append(positions[index])
            energies.append(evaluate(calculator, inp.with_positions(positions)).energy)
        # Use the displacement that was really applied after rounding.
        width = coordinates[0] - coordinates[1]
        if width == 0:
            raise InputError(f"step {step} Å vanishes in double precision at coordinate {index}")
        first[index] = (energies[0] - energies[1]) / width
        second[index] = ((energies[0] - base.energy) + (energies[1] - base.energy)) / (width / 2)
        largest = max(largest, *map(abs, energies))
    return first, second, largest
