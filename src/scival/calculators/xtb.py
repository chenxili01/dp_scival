"""xTB adapter based on tblite, the xtb developers' library with a Python API.

tblite works in atomic units and returns the gradient dE/dR in Hartree/Bohr.
"""

from __future__ import annotations

import numpy as np

from ..core.errors import CalculationError, ConvergenceError, DependencyError, InputError
from ..core.interfaces import Calculator
from ..core.models import ELEMENTS, CalculationInput, CalculationResult, runtime_environment
from ..core.units import BOHR_ANGSTROM, HARTREE_EV

METHODS = ("GFN2-xTB", "GFN1-xTB")
DEFAULTS = {
    "accuracy": 1.0,
    "max_iterations": 250,
    "electronic_temperature_hartree": 9.5e-4,
}
"""tblite's own defaults, set explicitly so that results record them."""


class XTBCalculator(Calculator):
    """GFN1-xTB and GFN2-xTB for molecules.

    ``inp.method`` selects the parametrization; ``inp.parameters`` accepts the keys of
    ``DEFAULTS``. Charge and multiplicity are required. Periodic systems and explicit bonds
    are rejected.
    """

    name = "tblite"

    def calculate(self, inp: CalculationInput) -> CalculationResult:
        """Run one SCF single point with gradient."""
        parameters = self._check(inp)
        try:
            from tblite import library
            from tblite.exceptions import TBLiteRuntimeError, TBLiteValueError
            from tblite.interface import Calculator as TBLiteCalculator
        except ImportError as exc:
            raise DependencyError(
                f"xTB needs tblite ({exc}); install it with: "
                "pip install 'scientific-validation-sdk[xtb]'"
            ) from exc

        numbers = np.array([ELEMENTS.index(s) + 1 for s in inp.symbols])
        unpaired = inp.multiplicity - 1
        try:
            calc = TBLiteCalculator(
                inp.method, numbers, inp.positions / BOHR_ANGSTROM, float(inp.charge), unpaired
            )
            calc.set("verbosity", 0)
            calc.set("accuracy", parameters["accuracy"])
            calc.set("max-iter", parameters["max_iterations"])
            calc.set("temperature", parameters["electronic_temperature_hartree"])
            raw = calc.singlepoint()
            energy, gradient = raw.get("energy"), raw.get("gradient")
            electrons = round(float(np.sum(raw.get("orbital-occupations"))))
        except (TBLiteRuntimeError, TBLiteValueError) as exc:
            error = ConvergenceError if "not converged" in str(exc) else CalculationError
            raise error(f"tblite failed: {exc}") from exc
        # tblite silently treats an odd-electron system with uhf=0 as a doublet.
        if electrons % 2 != unpaired % 2:
            raise InputError(
                f"multiplicity {inp.multiplicity} is impossible with {electrons} valence "
                f"electrons (charge {inp.charge})"
            )
        return CalculationResult(
            input=inp,
            energy=float(energy) * HARTREE_EV,
            forces=-np.asarray(gradient) * (HARTREE_EV / BOHR_ANGSTROM),
            backend=self.name,
            software_version=".".join(map(str, library.get_version())),
            energy_definition=f"{inp.method} total energy with electronic entropy term",
            parameters=parameters,
            environment=runtime_environment(),
            converged=True,  # tblite raises otherwise
        )

    @staticmethod
    def _check(inp: CalculationInput) -> dict[str, float]:
        if inp.method not in METHODS:
            raise InputError(f"method {inp.method!r} is not supported; use one of {METHODS}")
        unknown = sorted(inp.parameters.keys() - DEFAULTS.keys())
        if unknown:
            raise InputError(f"unknown xTB parameters {unknown}; known: {sorted(DEFAULTS)}")
        if inp.charge is None or inp.multiplicity is None:
            raise InputError("xTB needs an explicit charge and multiplicity")
        if any(inp.pbc) or inp.cell is not None or inp.bonds is not None:
            raise InputError("this adapter supports only molecules without cell, pbc or bonds")
        parameters = {**DEFAULTS, **inp.parameters}
        iterations = parameters["max_iterations"]
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise InputError("max_iterations must be a positive integer")
        for key in ("accuracy", "electronic_temperature_hartree"):
            value = parameters[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise InputError(f"{key} must be a positive number")
        return parameters
