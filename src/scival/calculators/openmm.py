"""OpenMM adapter for homogeneous Lennard-Jones clusters.

OpenMM works in nm and kJ/mol and returns forces (not gradients) in kJ/mol/nm.
"""

from __future__ import annotations

import numpy as np

from ..core.errors import CalculationError, DependencyError, InputError
from ..core.interfaces import Calculator
from ..core.models import CalculationInput, CalculationResult, runtime_environment
from ..core.units import KJ_MOL_EV

ANGSTROM_PER_NM = 10.0
LJ_ENERGY_DEFINITION = "potential energy, zero at infinite separation"


class OpenMMCalculator(Calculator):
    """Lennard-Jones cluster of one element, without cutoff.

        E = sum_{i<j} 4 epsilon [(sigma/r)^12 - (sigma/r)^6]

    ``inp.method`` must be ``"lennard-jones"`` and ``inp.parameters`` must hold ``sigma`` (Å)
    and ``epsilon`` (eV). The ``platform`` is part of the environment, not of the science:
    ``Reference`` uses double precision, others may use lower precision.
    """

    name = "openmm"

    def __init__(self, platform: str = "Reference") -> None:
        self.platform = platform

    def calculate(self, inp: CalculationInput) -> CalculationResult:
        """Build the system and evaluate energy and forces once."""
        sigma, epsilon = self._check(inp)
        try:
            import openmm
            from openmm import unit
        except ImportError as exc:
            raise DependencyError(
                f"OpenMM is not available ({exc}); install it with: "
                "pip install 'scientific-validation-sdk[openmm]'"
            ) from exc

        try:
            system = openmm.System()
            force = openmm.NonbondedForce()
            force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
            for _ in inp.symbols:
                system.addParticle(1.0)  # masses do not enter a single point
                force.addParticle(0.0, sigma / ANGSTROM_PER_NM, epsilon / KJ_MOL_EV)
            system.addForce(force)
            context = openmm.Context(
                system,
                openmm.VerletIntegrator(0.001),
                openmm.Platform.getPlatformByName(self.platform),
            )
            context.setPositions(inp.positions / ANGSTROM_PER_NM)
            state = context.getState(getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            forces = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
        except openmm.OpenMMException as exc:
            raise CalculationError(f"OpenMM failed: {exc}") from exc
        return CalculationResult(
            input=inp,
            energy=energy * KJ_MOL_EV,
            forces=np.asarray(forces) * (KJ_MOL_EV / ANGSTROM_PER_NM),
            backend=self.name,
            software_version=openmm.Platform.getOpenMMVersion(),
            energy_definition=LJ_ENERGY_DEFINITION,
            parameters=inp.parameters,
            environment=runtime_environment(openmm_platform=self.platform),
        )

    @staticmethod
    def _check(inp: CalculationInput) -> tuple[float, float]:
        if inp.method != "lennard-jones":
            raise InputError(f"method {inp.method!r} is not supported; use 'lennard-jones'")
        if len(set(inp.symbols)) != 1:
            raise InputError("the Lennard-Jones adapter supports a single element")
        if any(inp.pbc) or inp.cell is not None or inp.bonds is not None:
            raise InputError("the Lennard-Jones adapter supports no cell, pbc or bonds")
        if inp.charge not in (None, 0) or inp.multiplicity is not None:
            raise InputError("a Lennard-Jones cluster has no charge or multiplicity")
        if set(inp.parameters) != {"sigma", "epsilon"}:
            raise InputError(
                f"parameters must be sigma (Å) and epsilon (eV), got {sorted(inp.parameters)}"
            )
        for key, value in inp.parameters.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise InputError(f"{key} must be a positive number")
        return inp.parameters["sigma"], inp.parameters["epsilon"]
