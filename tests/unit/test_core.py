import json
from dataclasses import replace

import numpy as np
import pytest
from helpers import make_input, make_result

from scival import (
    CalculationInput,
    CalculationResult,
    ComparabilityError,
    ConvergenceError,
    InputError,
    ResultError,
    Status,
    TestResult,
    UnitError,
    check_comparable,
    check_result,
    evaluate,
)
from scival.core import units


def test_unit_factors_against_published_values():
    assert units.energy_factor("hartree") == pytest.approx(27.2113862, rel=1e-8)
    assert units.energy_factor("kJ/mol") == pytest.approx(1 / 96.4853321, rel=1e-8)
    assert units.energy_factor("kcal/mol") == pytest.approx(0.0433641, rel=1e-5)
    assert units.length_factor("bohr") == pytest.approx(0.529177211, rel=1e-8)
    assert units.force_factor("hartree/bohr") == pytest.approx(51.4220675, rel=1e-8)
    assert units.force_factor("kJ/mol/nm") == pytest.approx(1 / 964.853321, rel=1e-8)


@pytest.mark.parametrize("unit", ["parsec", "", None, "EV"])
def test_unknown_units(unit):
    for factor in (units.length_factor, units.energy_factor, units.force_factor):
        with pytest.raises(UnitError):
            factor(unit)


@pytest.mark.parametrize(
    "changes",
    [
        dict(symbols=()),
        dict(symbols="OHH"),
        dict(symbols=("O", "H", "Xx")),
        dict(symbols=("O", "H")),
        dict(positions=[[0, 0], [1, 0], [0, 1]]),
        dict(positions=[[0, 0, 0], [1, 0], [0, 1, 0]]),
        dict(positions=[[0, 0, np.nan], [1, 0, 0], [0, 1, 0]]),
        dict(method=""),
        dict(charge=0.5),
        dict(multiplicity=0),
        dict(pbc=(True, True, True)),
        dict(pbc=(True, True, True), cell=np.zeros((3, 3))),
        dict(bonds=[(0, 3)]),
        dict(bonds=[(1, 1)]),
        dict(parameters={"k": float("nan")}),
        dict(parameters={"k": object()}),
    ],
)
def test_invalid_input(changes):
    with pytest.raises(InputError):
        make_input(**changes)


def test_input_is_an_unmodified_read_only_copy():
    source = np.array([[0.1, 0, 0], [1, 0, 0], [0, 1, 0]])
    inp = make_input(positions=source)
    source[0, 0] = 9
    assert inp.positions[0, 0] == 0.1
    with pytest.raises(ValueError):
        inp.positions[0, 0] = 5


def test_json_round_trip_is_exact():
    inp = make_input(
        positions=np.random.default_rng(0).normal(size=(3, 3)),
        cell=np.eye(3) * 7.1,
        pbc=(True, False, True),
        bonds=[(0, 1), (0, 2)],
        charge=-1,
        multiplicity=2,
        parameters={"a": (1, 2), "b": np.float64(0.1)},
    )
    result = make_result(inp, energy=0.1 + 0.2, forces=inp.positions / 3)
    again = CalculationResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert again.to_dict() == result.to_dict()


def test_input_from_dict_converts_and_requires_units():
    data = make_input(cell=np.eye(3)).to_dict()
    inp = CalculationInput.from_dict({**data, "length_unit": "nm"})
    assert inp.positions[1, 0] == 10 and inp.cell[0, 0] == 10
    del data["length_unit"]
    with pytest.raises(InputError, match="length_unit"):
        CalculationInput.from_dict(data)


def test_check_result_converts_compatible_units():
    raw = make_result(energy=1.0, forces=np.ones((3, 3)), energy_unit="hartree", force_unit="hartree/bohr")
    out = check_result(raw)
    assert out.energy == units.HARTREE_EV
    assert out.forces[0, 0] == units.HARTREE_EV / units.BOHR_ANGSTROM
    assert (out.energy_unit, out.force_unit) == ("eV", "eV/Å")
    assert raw.energy == 1.0


@pytest.mark.parametrize(
    "changes, error",
    [
        (dict(energy=np.nan), ResultError),
        (dict(energy=np.inf), ResultError),
        (dict(forces=[[0, 0, 0], [0, np.nan, 0], [0, 0, 0]]), ResultError),
        (dict(forces=[[0, 0, 0], [0, -np.inf, 0], [0, 0, 0]]), ResultError),
        (dict(forces=np.zeros((2, 3))), ResultError),
        (dict(forces=np.zeros(9)), ResultError),
        (dict(energy_unit="furlong"), UnitError),
        (dict(force_unit="eV"), UnitError),
        (dict(software_version=""), ResultError),
        (dict(energy_definition=None), ResultError),
        (dict(converged=False), ConvergenceError),
    ],
)
def test_check_result_rejects(changes, error):
    with pytest.raises(error):
        check_result(make_result(**changes))


def test_nan_message_names_the_atom():
    with pytest.raises(ResultError, match=r"\[1\]"):
        check_result(make_result(forces=[[0, 0, 0], [0, np.nan, 0], [0, 0, 0]]))


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(symbols=("O", "H"), positions=np.zeros((2, 3))), "atom counts"),
        (dict(symbols=("H", "O", "H")), "atom 0"),
        (dict(positions=[[0, 0, 0], [0, 1, 0], [1, 0, 0]]), "structures differ"),
        (dict(charge=1), "charge"),
        (dict(cell=np.eye(3)), "cells"),
        (dict(bonds=[(0, 1)]), "bonds"),
        (dict(method="other"), "method"),
        (dict(parameters={"k": 2.0}), r"parameters\.k"),
    ],
)
def test_incompatible_inputs(changes, message):
    with pytest.raises(ComparabilityError, match=message):
        check_comparable(make_result(), make_result(make_input(**changes)))


def test_allowed_differences():
    a, b = make_result(), make_result(make_input(parameters={"k": 2.0}), software_version="2")
    with pytest.raises(ComparabilityError, match="software_version"):
        check_comparable(a, b, allowed_differences=["parameters"])
    found = check_comparable(a, b, allowed_differences=["parameters.k", "software_version"])
    assert found == {"software_version": ["1", "2"], "parameters.k": [1.0, 2.0]}
    with pytest.raises(InputError, match="versoin"):
        check_comparable(a, b, allowed_differences=["versoin"])


def test_energy_definition_must_match():
    other = make_result(energy_definition="formation energy")
    with pytest.raises(ComparabilityError, match="energy definitions"):
        check_comparable(make_result(), other, allowed_differences=["backend", "method"])


def test_evaluate_detects_modified_input():
    class Reorders:
        name = "reorders"

        def calculate(self, inp):
            return make_result(replace(inp, symbols=inp.symbols[::-1]))

    with pytest.raises(ResultError, match="modified.*symbols"):
        evaluate(Reorders(), make_input())


def test_test_result_json_is_strict():
    result = TestResult("v", Status.FAIL, "m", metrics={"a": np.float64(1), "b": np.nan, "c": np.arange(2)})
    data = json.loads(result.to_json())
    assert data["status"] == "FAIL"
    assert data["metrics"] == {"a": 1.0, "b": "nan", "c": [0, 1]}
