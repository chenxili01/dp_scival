"""Adapter behaviour that needs no third-party package."""

import sys
from dataclasses import replace

import pytest
from helpers import load_input

from scival import DependencyError, InputError
from scival.calculators import OpenMMCalculator, XTBCalculator

WATER, ARGON = load_input("water.json"), load_input("argon3.json")


@pytest.mark.parametrize(
    "calculator, inp, module",
    [(XTBCalculator(), WATER, "tblite"), (OpenMMCalculator(), ARGON, "openmm")],
)
def test_missing_dependency_has_install_hint(monkeypatch, calculator, inp, module):
    monkeypatch.setitem(sys.modules, module, None)  # makes the import fail
    with pytest.raises(DependencyError, match="pip install"):
        calculator.calculate(inp)


@pytest.mark.parametrize(
    "changes",
    [
        dict(method="GFN9"),
        dict(charge=None),
        dict(multiplicity=None),
        dict(bonds=[(0, 1)]),
        dict(cell=[[9, 0, 0], [0, 9, 0], [0, 0, 9]], pbc=(True,) * 3),
        dict(parameters={"acuracy": 1}),
        dict(parameters={"max_iterations": 0}),
        dict(parameters={"accuracy": -1}),
    ],
)
def test_xtb_rejects_unsupported_input(changes):
    with pytest.raises(InputError):
        XTBCalculator().calculate(replace(WATER, **changes))


@pytest.mark.parametrize(
    "changes",
    [
        dict(method="coulomb"),
        dict(symbols=("Ar", "Ar", "Ne")),
        dict(charge=1),
        dict(multiplicity=1),
        dict(bonds=[(0, 1)]),
        dict(parameters={"sigma": 3.4}),
        dict(parameters={"sigma": 3.4, "epsilon": "large"}),
    ],
)
def test_openmm_rejects_unsupported_input(changes):
    with pytest.raises(InputError):
        OpenMMCalculator().calculate(replace(ARGON, **changes))
