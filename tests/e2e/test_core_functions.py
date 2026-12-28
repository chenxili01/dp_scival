"""Functional tests T01 to T12 of the requirements, run through the public API."""

from dataclasses import replace

import pytest
from helpers import load_input, perturbed
from potentials.harmonic import harmonic_calculator
from potentials.lennard_jones import analytical_calculator

from scival import BaselineStore, Status, TestCase, TestRunner
from scival.calculators import OpenMMCalculator, XTBCalculator
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)

HARMONIC = load_input("harmonic3.json")
COMPARE = NumericalComparison(energy_tolerance=1e-4, force_tolerance=1e-3)
GRADIENT = EnergyForceConsistency(force_tolerance=1e-5)
TRANSLATION = TranslationalInvariance(energy_tolerance=1e-8, force_tolerance=1e-8)


def run(validator, **case):
    (outcome,) = TestRunner().run([TestCase("case", [validator], **case)])
    assert outcome.status is not Status.ERROR, outcome.message
    return outcome


@pytest.fixture(scope="module")
def water():
    pytest.importorskip("tblite", reason="tblite is not installed")
    return XTBCalculator().calculate(load_input("water.json"))


def test_t01_actual_xtb_calculation(water):
    validator = EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8)
    outcome = run(validator, input=water.input, calculator=XTBCalculator())
    assert outcome.status is Status.PASS
    assert outcome.details["calculation"]["backend"] == "tblite"


def test_t02_actual_openmm_calculation():
    pytest.importorskip("openmm", reason="OpenMM is not installed")
    argon = load_input("argon3.json")
    validator = NumericalComparison(
        energy_tolerance=1e-10,
        force_tolerance=1e-10,
        allowed_differences=["backend", "software_version"],
    )
    reference = analytical_calculator().calculate(argon)
    outcome = run(validator, input=argon, calculator=OpenMMCalculator(), reference=reference)
    assert outcome.status is Status.PASS


def test_t03_identical_results(water):
    outcome = run(COMPARE, result=water, reference=water)
    assert outcome.status is Status.PASS
    assert outcome.metrics["max_force_deviation_eV_per_A"] == 0
    assert outcome.metrics["max_force_deviation_atom_index"] is None


def test_t04_perturbation_within_tolerance(water):
    changed = perturbed(water, energy=5e-5, atom=1, force=(5e-4, 0, 0))
    assert run(COMPARE, result=changed, reference=water).status is Status.PASS


def test_t05_energy_beyond_tolerance(water):
    outcome = run(COMPARE, result=perturbed(water, energy=2e-4), reference=water)
    assert outcome.status is Status.FAIL and "energy" in outcome.message


@pytest.mark.parametrize("atom, element", [(0, "O"), (1, "H"), (2, "H")])
def test_t06_force_error_is_localized(water, atom, element):
    changed = perturbed(water, atom=atom, force=(0, 0, 0.01))
    outcome = run(COMPARE, result=changed, reference=water)
    assert outcome.status is Status.FAIL
    assert outcome.metrics["max_force_deviation_atom_index"] == atom
    assert outcome.metrics["max_force_deviation_element"] == element


@pytest.mark.parametrize(
    "validator, version, status",
    [
        pytest.param(GRADIENT, "V1", Status.PASS, id="T07"),
        pytest.param(GRADIENT, "V2", Status.FAIL, id="T08"),
        pytest.param(TRANSLATION, "V1", Status.PASS, id="T09"),
        pytest.param(TRANSLATION, "V3", Status.FAIL, id="T10"),
    ],
)
def test_t07_to_t10_scientific_checks(validator, version, status):
    outcome = run(validator, input=HARMONIC, calculator=harmonic_calculator(version))
    assert outcome.status is status


@pytest.mark.parametrize(
    "k, status",
    [pytest.param(2.0, Status.PASS, id="T11"), pytest.param(2.1, Status.FAIL, id="T12")],
)
def test_t11_t12_regression(tmp_path, k, status):
    store = BaselineStore(tmp_path)
    store.save("harmonic", harmonic_calculator().calculate(HARMONIC))
    outcome = run(
        NumericalComparison(
            energy_tolerance=1e-4, force_tolerance=1e-3, allowed_differences=["parameters.k"]
        ),
        input=replace(HARMONIC, parameters={**HARMONIC.parameters, "k": k}),
        calculator=harmonic_calculator(),
        reference=lambda: store.load("harmonic"),
    )
    assert outcome.status is status


def test_xtb_regression_against_a_stored_baseline(water, tmp_path):
    store = BaselineStore(tmp_path)
    store.save("water", water)
    case = dict(input=water.input, calculator=XTBCalculator(), reference=lambda: store.load("water"))
    assert run(COMPARE, **case).status is Status.PASS
