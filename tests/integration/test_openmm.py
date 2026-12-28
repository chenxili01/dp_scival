from dataclasses import replace

import numpy as np
import pytest
from helpers import load_input
from potentials.lennard_jones import analytical_calculator

from scival import CalculationError, CalculationInput, Status
from scival.calculators import OpenMMCalculator
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)

pytest.importorskip("openmm", reason="OpenMM is not installed")

ARGON = load_input("argon3.json")
CALC = OpenMMCalculator()


def test_matches_analytical_reference():
    compare = NumericalComparison(
        energy_tolerance=1e-10,
        force_tolerance=1e-10,
        allowed_differences=["backend", "software_version"],
    )
    outcome = compare.validate(
        CALC.calculate(ARGON), reference=analytical_calculator().calculate(ARGON)
    )
    assert outcome.status is Status.PASS, outcome.message


def test_dimer_by_hand():
    # At r = sigma: E = 0 and the repulsive force is 24 epsilon / sigma.
    # At r = 2^(1/6) sigma: E = -epsilon and the force vanishes.
    def dimer(r):
        return CalculationInput(
            symbols=("Ar", "Ar"),
            positions=[[0, 0, 0], [r, 0, 0]],
            method="lennard-jones",
            parameters={"sigma": 3.0, "epsilon": 0.01},
        )

    contact = CALC.calculate(dimer(3.0))
    assert contact.energy == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(contact.forces, [[-0.08, 0, 0], [0.08, 0, 0]], atol=1e-10)
    minimum = CALC.calculate(dimer(3.0 * 2 ** (1 / 6)))
    assert minimum.energy == pytest.approx(-0.01, abs=1e-12)
    np.testing.assert_allclose(minimum.forces, 0, atol=1e-10)


def test_scientific_validation():
    result = CALC.calculate(ARGON)
    for validator in (
        EnergyForceConsistency(force_tolerance=1e-6),
        TranslationalInvariance(energy_tolerance=1e-10, force_tolerance=1e-10),
    ):
        outcome = validator.validate(result, calculator=CALC)
        assert outcome.status is Status.PASS, outcome.message


def test_platform_change_is_a_real_environment_change():
    outcome = NumericalComparison(energy_tolerance=1e-6, force_tolerance=1e-6).validate(
        OpenMMCalculator("CPU").calculate(ARGON), reference=CALC.calculate(ARGON)
    )
    assert outcome.status is Status.PASS, outcome.message
    assert outcome.metrics["max_force_deviation_eV_per_A"] > 0  # single precision
    assert outcome.details["candidate_environment"]["openmm_platform"] == "CPU"


def test_backend_failures():
    with pytest.raises(CalculationError, match="NoSuchPlatform"):
        OpenMMCalculator("NoSuchPlatform").calculate(ARGON)
    # Coinciding atoms: whatever the backend returns must not pass as a valid result.
    from scival import ResultError, evaluate

    with pytest.raises((CalculationError, ResultError)):
        evaluate(CALC, replace(ARGON, positions=np.zeros((3, 3))))
