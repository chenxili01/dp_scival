"""Scientific correctness: energy-force consistency and translational invariance.

Expected: V1 and V4 pass both, V2 fails the gradient check, V3 fails the translation check.
V4 shows the limit of these checks: a wrong force constant is still a consistent model.
"""

from common import load_input, show
from potentials.harmonic import VERSIONS, harmonic_calculator

from scival import TestCase, TestRunner
from scival.calculators import OpenMMCalculator, XTBCalculator
from scival.validators import EnergyForceConsistency, TranslationalInvariance

analytic = [
    EnergyForceConsistency(force_tolerance=1e-5, diagnostic_steps=[1e-2, 1e-4]),
    TranslationalInvariance(energy_tolerance=1e-8, force_tolerance=1e-8),
]
# SCF energies are converged to a threshold, not to round-off.
scf = [
    EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8),
    TranslationalInvariance(energy_tolerance=1e-6, force_tolerance=1e-4),
]

cases = [
    TestCase(
        f"harmonic {version}",
        analytic,
        input=load_input("harmonic3.json"),
        calculator=harmonic_calculator(version),
    )
    for version in VERSIONS
]
cases.append(
    TestCase("OpenMM Ar3", analytic, input=load_input("argon3.json"), calculator=OpenMMCalculator())
)
cases.append(TestCase("xTB water", scf, input=load_input("water.json"), calculator=XTBCalculator()))

show(TestRunner().run(cases))
