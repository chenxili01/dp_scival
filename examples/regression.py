"""Regression: does a new version still reproduce the stored baseline?

V1 is validated and stored. V1 then passes, and V2, V3 and V4 fail. A deliberate change of an
input parameter (last case) must be permitted explicitly and is then reported as a deviation.
"""

import tempfile
from dataclasses import replace

from common import load_input, show
from potentials.harmonic import VERSIONS, harmonic_calculator

from scival import BaselineStore, TestCase, TestRunner
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)

inp = load_input("harmonic3.json")
runner = TestRunner()

with tempfile.TemporaryDirectory() as directory:  # use a permanent directory in practice
    store = BaselineStore(directory)
    baseline = harmonic_calculator("V1").calculate(inp)
    validations = runner.run_case(
        TestCase(
            "baseline candidate",
            [
                EnergyForceConsistency(force_tolerance=1e-5),
                TranslationalInvariance(energy_tolerance=1e-8, force_tolerance=1e-8),
            ],
            result=baseline,
            calculator=harmonic_calculator("V1"),
        )
    )
    store.save("harmonic3", baseline, validations)

    def regression(name, calculator, system=inp, allowed=("software_version",)):
        return TestCase(
            name,
            [
                NumericalComparison(
                    energy_tolerance=1e-4, force_tolerance=1e-3, allowed_differences=allowed
                )
            ],
            input=system,
            calculator=calculator,
            reference=lambda: store.load("harmonic3"),
        )

    cases = [regression(f"harmonic {v}", harmonic_calculator(v)) for v in VERSIONS]
    changed = replace(inp, parameters={**inp.parameters, "k": 2.2})
    cases.append(
        regression("k changed to 2.2", harmonic_calculator("V1"), changed, ["parameters.k"])
    )
    show(validations + runner.run(cases))
