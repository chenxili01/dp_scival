"""Explicit unit conversion to the canonical units Å, eV and eV/Å (CODATA 2022)."""

from .errors import UnitError

LENGTH_UNIT = "Å"
ENERGY_UNIT = "eV"
FORCE_UNIT = "eV/Å"

HARTREE_EV = 27.211386245981
BOHR_ANGSTROM = 0.529177210544
# 1 kJ/mol in eV = 1000 / (N_A * e); exact in the SI.
KJ_MOL_EV = 1000.0 / (6.02214076e23 * 1.602176634e-19)

_LENGTH = {"Å": 1.0, "angstrom": 1.0, "nm": 10.0, "bohr": BOHR_ANGSTROM}
_ENERGY = {
    "eV": 1.0,
    "meV": 1e-3,
    "hartree": HARTREE_EV,
    "kJ/mol": KJ_MOL_EV,
    "kcal/mol": 4.184 * KJ_MOL_EV,
}


def _lookup(table: dict[str, float], unit: object, kind: str) -> float:
    if not isinstance(unit, str) or unit not in table:
        raise UnitError(f"unsupported {kind} unit {unit!r}; supported: {', '.join(table)}")
    return table[unit]


def length_factor(unit: str) -> float:
    """Factor that converts a length in ``unit`` to Å."""
    return _lookup(_LENGTH, unit, "length")


def energy_factor(unit: str) -> float:
    """Factor that converts an energy in ``unit`` to eV."""
    return _lookup(_ENERGY, unit, "energy")


def force_factor(unit: str) -> float:
    """Factor that converts a force in ``"<energy>/<length>"`` to eV/Å."""
    energy, sep, length = unit.rpartition("/") if isinstance(unit, str) else ("", "", "")
    if not sep:
        raise UnitError(f"unsupported force unit {unit!r}; expected '<energy>/<length>'")
    return energy_factor(energy) / length_factor(length)
