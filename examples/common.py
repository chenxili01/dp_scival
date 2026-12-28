"""Helpers shared by the examples."""

import json
from pathlib import Path

from scival import CalculationInput

HERE = Path(__file__).parent


def load_input(name):
    """Read a calculation input from ``examples/inputs``."""
    return CalculationInput.from_dict(json.loads((HERE / "inputs" / name).read_text(encoding="utf-8")))


def show(results):
    """Print one line per result."""
    for r in results:
        print(f"{r.status.value:<13}{r.case}  [{r.validator}]\n{'':13}{r.message}")
