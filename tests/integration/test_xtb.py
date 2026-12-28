from dataclasses import replace

import numpy as np
import pytest
from helpers import load_input

from scival import CalculationError, CalculationInput, ConvergenceError, InputError, Status
from scival.calculators import XTBCalculator
from scival.validators import EnergyForceConsistency, TranslationalInvariance

tblite = pytest.importorskip("tblite.interface", reason="tblite is not installed")

WATER = load_input("water.json")
CALC = XTBCalculator()
# CODATA 2018 values, typed here independently of scival.core.units.
HARTREE, BOHR = 27.211386245988, 0.529177210903


def test_energy_matches_tblite_documentation():
    # SiH4, GFN2-xTB: -3.7632337506836944 Hartree in the tblite Result docstring.
    d = 1.617683897558 * BOHR
    silane = CalculationInput(
        symbols=("Si", "H", "H", "H", "H"),
        positions=[[0, 0, 0], [d, d, -d], [-d, -d, -d], [d, -d, d], [-d, d, d]],
        method="GFN2-xTB",
        charge=0,
        multiplicity=1,
    )
    assert CALC.calculate(silane).energy == pytest.approx(-3.7632337506836944 * HARTREE, rel=1e-8)


def test_units_sign_and_order_against_raw_tblite():
    result = CALC.calculate(WATER)
    raw = tblite.Calculator("GFN2-xTB", np.array([8, 1, 1]), WATER.positions / BOHR, 0.0, 0)
    raw.set("verbosity", 0)
    raw = raw.singlepoint()
    assert result.energy == pytest.approx(raw.get("energy") * HARTREE, rel=1e-8)
    np.testing.assert_allclose(result.forces, -raw.get("gradient") * HARTREE / BOHR, atol=1e-6)
    assert result.input.to_dict() == WATER.to_dict()
    assert result.converged is True
    assert result.parameters["accuracy"] == 1.0
    # The stretched O-H bond (atom 1, along +x) must be pulled back towards oxygen.
    assert result.forces[1, 0] < -1


def test_atom_order_is_preserved():
    order = [2, 0, 1]
    permuted = replace(
        WATER, symbols=tuple(WATER.symbols[i] for i in order), positions=WATER.positions[order]
    )
    a, b = CALC.calculate(WATER), CALC.calculate(permuted)
    np.testing.assert_allclose(b.forces, a.forces[order], atol=1e-6)


@pytest.mark.parametrize("method", ["GFN2-xTB", "GFN1-xTB"])
def test_scientific_validation(method):
    result = CALC.calculate(replace(WATER, method=method))
    gradient = EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8)
    shift = TranslationalInvariance(energy_tolerance=1e-6, force_tolerance=1e-4)
    for validator in (gradient, shift):
        outcome = validator.validate(result, calculator=CALC)
        assert outcome.status is Status.PASS, outcome.message


def test_forces_match_the_free_energy_at_high_electronic_temperature():
    # Holds only if the reported energy includes the entropy term, as energy_definition says.
    hot = replace(WATER, parameters={"electronic_temperature_hartree": 0.05})
    gradient = EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8)
    assert CALC.calculate(hot).energy < CALC.calculate(WATER).energy - 0.01
    outcome = gradient.validate(CALC.calculate(hot), calculator=CALC)
    assert outcome.status is Status.PASS, outcome.message


def test_radical_cation_needs_the_right_multiplicity():
    CALC.calculate(replace(WATER, charge=1, multiplicity=2))
    with pytest.raises(InputError, match="7 valence"):
        CALC.calculate(replace(WATER, charge=1, multiplicity=1))
    with pytest.raises(CalculationError):
        CALC.calculate(replace(WATER, multiplicity=2))


def test_unconverged_scf():
    with pytest.raises(ConvergenceError):
        CALC.calculate(replace(WATER, parameters={"max_iterations": 2}))


def test_backend_failure():
    with pytest.raises(CalculationError):
        CALC.calculate(replace(WATER, positions=np.zeros((3, 3))))
