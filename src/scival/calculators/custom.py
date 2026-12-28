"""Adapter for potentials written as Python functions or classes."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..core.errors import CalculationError
from ..core.interfaces import Calculator, Capabilities
from ..core.models import CalculationInput, CalculationResult, runtime_environment
from ..core.units import energy_factor, force_factor

Potential = Callable[[CalculationInput], "tuple[float, np.ndarray]"]


class CustomCalculator(Calculator):
    """Wrap ``potential(inp) -> (energy, forces)``, a function or an object with ``__call__``.

    The potential reads coordinates in Å from ``inp.positions`` and its own settings from
    ``inp.parameters``. Its output is converted from ``energy_unit`` and ``force_unit``.
    Set ``returns_gradient=True`` if the second value is dE/dx instead of the force.
    """

    def __init__(
        self,
        potential: Potential,
        *,
        name: str,
        version: str,
        energy_definition: str,
        capabilities: Capabilities = Capabilities(),
        energy_unit: str = "eV",
        force_unit: str = "eV/Å",
        returns_gradient: bool = False,
    ) -> None:
        self.potential = potential
        self.name = name
        self.version = version
        self.energy_definition = energy_definition
        self.capabilities = capabilities
        self._energy_factor = energy_factor(energy_unit)
        self._force_factor = force_factor(force_unit) * (-1.0 if returns_gradient else 1.0)

    def calculate(self, inp: CalculationInput) -> CalculationResult:
        """Evaluate the potential."""
        try:
            energy, forces = self.potential(inp)
            energy = float(energy) * self._energy_factor
            forces = np.asarray(forces, dtype=float) * self._force_factor
        except Exception as exc:
            raise CalculationError(f"{self.name} failed: {type(exc).__name__}: {exc}") from exc
        return CalculationResult(
            input=inp,
            energy=energy,
            forces=forces,
            backend=self.name,
            software_version=self.version,
            energy_definition=self.energy_definition,
            parameters=inp.parameters,
            environment=runtime_environment(),
        )
