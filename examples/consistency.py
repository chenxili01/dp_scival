"""Environment migration: is a result reproduced in another computing environment?

The OpenMM cases compare two real environments, the double-precision Reference platform and
the CPU platform. The xTB cases imitate a change by perturbing a real result.
"""

from dataclasses import replace

from common import load_input, show

from scival import TestCase, TestRunner
from scival.calculators import OpenMMCalculator, XTBCalculator
from scival.validators import NumericalComparison

tolerances = NumericalComparison(energy_tolerance=1e-5, force_tolerance=1e-4)


def perturb(result, energy=0.0, atom=0, force_x=0.0):
    """Return a copy with an artificial energy shift and an error on one force component."""
    forces = result.forces.copy()
    forces[atom, 0] += force_x
    return replace(result, energy=result.energy + energy, forces=forces)


water = XTBCalculator().calculate(load_input("water.json"))
argon = load_input("argon3.json")
reference = OpenMMCalculator("Reference").calculate(argon)

show(
    TestRunner().run(
        [
            TestCase(
                "Ar3: Reference -> CPU platform",
                [tolerances],
                input=argon,
                calculator=OpenMMCalculator("CPU"),
                reference=reference,
            ),
            TestCase(
                "water: small perturbation",
                [tolerances],
                result=perturb(water, energy=5e-6, atom=1, force_x=5e-5),
                reference=water,
            ),
            TestCase(
                "water: energy shifted by 1 meV",
                [tolerances],
                result=perturb(water, energy=1e-3),
                reference=water,
            ),
            TestCase(
                "water: force error on atom 2",
                [tolerances],
                result=perturb(water, atom=2, force_x=0.01),
                reference=water,
            ),
            TestCase(
                "water: different software version (not a pure migration)",
                [tolerances],
                result=replace(water, software_version="0.0.0"),
                reference=water,
            ),
        ]
    )
)
