"""Pairwise harmonic potential in four versions, V1 correct and V2 to V4 with one fault each.

    E = sum_{i<j} k/2 (r_ij - r0)^2

Input parameters: ``k`` in eV/Å^2 and ``r0`` in Å.
"""

import numpy as np

from scival.calculators import CustomCalculator

ENERGY_DEFINITION = "potential energy, zero with all pairs at r0"


class PairHarmonic:
    """V1: energy and analytical forces."""

    def __call__(self, inp):
        k, r0 = inp.parameters["k"], inp.parameters["r0"]
        x = inp.positions
        energy, forces = 0.0, np.zeros_like(x)
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                vector = x[j] - x[i]
                r = np.linalg.norm(vector)
                energy += 0.5 * k * (r - r0) ** 2
                pull = k * (r - r0) * vector / r
                forces[i] += pull
                forces[j] -= pull
        return energy, forces


class ReversedForces(PairHarmonic):
    """V2: the force has the wrong sign."""

    def __call__(self, inp):
        energy, forces = super().__call__(inp)
        return energy, -forces


class PositionDependent(PairHarmonic):
    """V3: an extra term ``a/2 sum_i |x_i|^2`` with its correct force.

    The model is still meant to be translationally invariant, so this is a defect here. In a
    model with a real external field the same term would be legitimate.
    """

    strength = 0.05  # eV/Å^2

    def __call__(self, inp):
        energy, forces = super().__call__(inp)
        x = inp.positions
        return energy + 0.5 * self.strength * (x**2).sum(), forces - self.strength * x


class WrongForceConstant(PairHarmonic):
    """V4: the implementation scales the requested force constant by 1.05."""

    def __call__(self, inp):
        energy, forces = super().__call__(inp)
        return 1.05 * energy, 1.05 * forces


VERSIONS = {
    "V1": PairHarmonic,
    "V2": ReversedForces,
    "V3": PositionDependent,
    "V4": WrongForceConstant,
}


def harmonic_calculator(version="V1"):
    """Return the calculator for one version."""
    return CustomCalculator(
        VERSIONS[version](),
        name="pair-harmonic",
        version=version,
        energy_definition=ENERGY_DEFINITION,
    )
