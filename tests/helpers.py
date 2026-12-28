"""Synthetic data shared by the tests."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from scival import CalculationInput, CalculationResult

INPUTS = Path(__file__).parents[1] / "examples" / "inputs"


def load_input(name):
    return CalculationInput.from_dict(json.loads((INPUTS / name).read_text(encoding="utf-8")))


def make_input(**changes):
    data = dict(
        symbols=("O", "H", "H"),
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        method="synthetic",
        parameters={"k": 1.0},
    )
    return CalculationInput(**{**data, **changes})


def make_result(inp=None, **changes):
    inp = inp or make_input()
    data = dict(
        input=inp,
        energy=-1.0,
        forces=np.zeros((len(inp.symbols), 3)),
        backend="mock",
        software_version="1",
        energy_definition="synthetic",
        parameters=inp.parameters,
    )
    return CalculationResult(**{**data, **changes})


def perturbed(result, energy=0.0, atom=0, force=(0.0, 0.0, 0.0)):
    forces = result.forces.copy()
    forces[atom] += force
    return replace(result, energy=result.energy + energy, forces=forces)
