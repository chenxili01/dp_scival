"""Batch execution: all statuses in one run, and failures that do not stop it.

Usage: python examples/batch.py [report.json]
"""

import sys

from common import load_input, show
from potentials.harmonic import harmonic_calculator
from potentials.lennard_jones import analytical_calculator

from scival import BaselineStore, Capabilities, TestCase, TestRunner, summarize, write_report
from scival.calculators import CustomCalculator, OpenMMCalculator, XTBCalculator
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)


def broken(inp):
    """Stand in for a backend that crashes."""
    raise RuntimeError("simulated crash")


def trap(inp):
    """Harmonic trap at the origin: a legitimate external field."""
    return 0.5 * (inp.positions**2).sum(), -inp.positions


harmonic, argon, water = map(load_input, ("harmonic3.json", "argon3.json", "water.json"))
gradient = EnergyForceConsistency(force_tolerance=1e-5)
translation = TranslationalInvariance(energy_tolerance=1e-8, force_tolerance=1e-8)

cases = [
    TestCase(
        "backend crash",
        [gradient],
        input=harmonic,
        calculator=CustomCalculator(broken, name="broken", version="1", energy_definition="none"),
    ),
    TestCase(
        "missing baseline",
        [NumericalComparison(energy_tolerance=1e-4, force_tolerance=1e-3)],
        input=harmonic,
        calculator=harmonic_calculator(),
        reference=lambda: BaselineStore("no-such-directory").load("harmonic3"),
    ),
    TestCase(
        "external trap",
        [gradient, translation],
        input=harmonic,
        calculator=CustomCalculator(
            trap,
            name="trap",
            version="1",
            energy_definition="potential energy, zero at the origin",
            capabilities=Capabilities(translation_invariant=False),
        ),
    ),
    TestCase(
        "step too small",
        [EnergyForceConsistency(force_tolerance=1e-5, step=1e-12)],
        input=harmonic,
        calculator=harmonic_calculator(),
    ),
    TestCase("reversed forces", [gradient], input=harmonic, calculator=harmonic_calculator("V2")),
    TestCase(
        "OpenMM against analytical expression",
        [
            NumericalComparison(
                energy_tolerance=1e-9,
                force_tolerance=1e-9,
                allowed_differences=["backend", "software_version"],
            ),
            gradient,
            translation,
        ],
        input=argon,
        calculator=OpenMMCalculator(),
        reference=lambda: analytical_calculator().calculate(argon),
    ),
    TestCase(
        "xTB water",
        [EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8)],
        input=water,
        calculator=XTBCalculator(),
    ),
]

results = TestRunner().run(cases)
show(results)
print(summarize(results))
if len(sys.argv) > 1:
    write_report(results, sys.argv[1])
