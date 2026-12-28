"""Analytical Lennard-Jones reference in plain Python, independent of the OpenMM adapter."""

import math

from scival.calculators import CustomCalculator


def lennard_jones(inp):
    """Energy (eV) and forces (eV/Å); dE/dr = -24 eps/r [2 (s/r)^12 - (s/r)^6]."""
    sigma, epsilon = inp.parameters["sigma"], inp.parameters["epsilon"]
    x = inp.positions.tolist()
    energy, forces = 0.0, [[0.0] * 3 for _ in x]
    for i in range(len(x)):
        for j in range(i):
            d = [a - b for a, b in zip(x[i], x[j])]
            r = math.sqrt(sum(c * c for c in d))
            attraction = (sigma / r) ** 6
            repulsion = attraction**2
            energy += 4 * epsilon * (repulsion - attraction)
            slope = -24 * epsilon / r * (2 * repulsion - attraction)
            for axis in range(3):
                forces[i][axis] -= slope * d[axis] / r
                forces[j][axis] += slope * d[axis] / r
    return energy, forces


def analytical_calculator():
    """Return the reference as a calculator."""
    return CustomCalculator(
        lennard_jones,
        name="analytical-lj",
        version="1",
        energy_definition="potential energy, zero at infinite separation",
    )
