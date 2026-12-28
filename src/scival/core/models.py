"""Data contracts for computational input and output."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from .errors import InputError, ResultError
from .units import ENERGY_UNIT, FORCE_UNIT, LENGTH_UNIT, length_factor

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm "
    "Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th "
    "Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
"""Element symbols; the atomic number is the index plus one."""


def _numpy_to_python(obj: Any) -> Any:
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def _plain_dict(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Copy a mapping into plain JSON types, so that stored and live values compare equal."""
    if not isinstance(value, Mapping):
        raise InputError(f"{name} must be a mapping")
    try:
        return json.loads(json.dumps(dict(value), default=_numpy_to_python, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must hold finite, JSON-serializable values: {exc}") from exc


def _float_array(value: Any) -> np.ndarray:
    array = np.array(value, dtype=np.float64)  # always a copy
    array.setflags(write=False)
    return array


def runtime_environment(**extra: Any) -> dict[str, Any]:
    """Describe the Python environment; adapters add backend details through ``extra``."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        **extra,
    }


@dataclass(frozen=True, eq=False)
class CalculationInput:
    """One atomistic system and the method to apply to it.

    Positions and cell vectors are in Å. ``charge`` and ``multiplicity`` (2S+1) are ``None``
    when they have no meaning for the method. ``bonds`` lists 0-based atom index pairs.
    Invalid data raises ``InputError``; nothing is reordered or corrected.
    """

    symbols: tuple[str, ...]
    positions: np.ndarray
    method: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    charge: int | None = None
    multiplicity: int | None = None
    cell: np.ndarray | None = None
    pbc: tuple[bool, bool, bool] = (False, False, False)
    bonds: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.symbols, str):
            raise InputError("symbols must be a sequence such as ('O', 'H', 'H'), not a string")
        symbols = tuple(self.symbols)
        unknown = [s for s in symbols if s not in ELEMENTS]
        if not symbols or unknown:
            raise InputError(f"unknown element symbols {unknown}" if symbols else "no atoms given")
        try:
            positions = _float_array(self.positions)
            cell = None if self.cell is None else _float_array(self.cell)
        except (TypeError, ValueError) as exc:
            raise InputError(f"positions and cell must be numeric arrays: {exc}") from exc
        if positions.shape != (len(symbols), 3):
            raise InputError(
                f"positions have shape {positions.shape}, expected ({len(symbols)}, 3) "
                f"for {len(symbols)} symbols"
            )
        if not np.isfinite(positions).all():
            raise InputError("positions contain NaN or Inf")
        if cell is not None and (cell.shape != (3, 3) or not np.isfinite(cell).all()):
            raise InputError("cell must be a finite (3, 3) array of row vectors")
        pbc = tuple(self.pbc)
        if len(pbc) != 3 or not all(isinstance(p, (bool, np.bool_)) for p in pbc):
            raise InputError("pbc must be three booleans")
        if any(pbc) and (cell is None or np.linalg.matrix_rank(cell) < 3):
            raise InputError("periodic boundary conditions need a cell with nonzero volume")
        if not isinstance(self.method, str) or not self.method:
            raise InputError("method must be a non-empty string")
        for name in ("charge", "multiplicity"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise InputError(f"{name} must be an integer or None")
        if self.multiplicity is not None and self.multiplicity < 1:
            raise InputError("multiplicity is 2S+1 and must be at least 1")
        bonds = self.bonds
        if bonds is not None:
            try:
                bonds = tuple((int(i), int(j)) for i, j in bonds)
            except (TypeError, ValueError) as exc:
                raise InputError(f"bonds must be pairs of atom indices: {exc}") from exc
            if any(i == j or not (0 <= i < len(symbols) and 0 <= j < len(symbols)) for i, j in bonds):
                raise InputError("bonds must join two different, existing atoms (0-based indices)")
        for name, value in {
            "symbols": symbols,
            "positions": positions,
            "cell": cell,
            "pbc": tuple(bool(p) for p in pbc),
            "bonds": bonds,
            "parameters": _plain_dict(self.parameters, "parameters"),
        }.items():
            object.__setattr__(self, name, value)

    def with_positions(self, positions: np.ndarray) -> CalculationInput:
        """Return the same system and method at other coordinates (Å)."""
        return replace(self, positions=positions)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        return {
            "symbols": list(self.symbols),
            "positions": self.positions.tolist(),
            "length_unit": LENGTH_UNIT,
            "method": self.method,
            "parameters": _plain_dict(self.parameters, "parameters"),
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "cell": None if self.cell is None else self.cell.tolist(),
            "pbc": list(self.pbc),
            "bonds": None if self.bonds is None else [list(b) for b in self.bonds],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalculationInput:
        """Build from ``to_dict`` output or a hand-written file.

        ``length_unit`` is required and applies to positions and cell; both are converted to Å.
        """
        try:
            data = dict(data)
            factor = length_factor(data.pop("length_unit"))
            data["positions"] = np.array(data["positions"], dtype=float) * factor
            if data.get("cell") is not None:
                data["cell"] = np.array(data["cell"], dtype=float) * factor
            return cls(**data)
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f"invalid calculation input: {type(exc).__name__}: {exc}") from exc


@dataclass(frozen=True, eq=False)
class CalculationResult:
    """Energy, forces and provenance of one calculation.

    Construction does not judge the values: a result may hold NaN, a wrong shape or foreign
    units so that it can be loaded and diagnosed. ``check_result`` decides whether it is usable.

    ``parameters`` are the effective ones, including backend defaults. ``energy_definition``
    names the kind of energy and its zero; only equal definitions are compared.
    ``converged`` is ``None`` when convergence has no meaning or is not reported.
    ``environment`` describes where the calculation ran.
    """

    input: CalculationInput
    energy: float
    forces: np.ndarray
    backend: str
    software_version: str
    energy_definition: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, Any] = field(default_factory=dict)
    converged: bool | None = None
    energy_unit: str = ENERGY_UNIT
    force_unit: str = FORCE_UNIT

    def __post_init__(self) -> None:
        try:
            energy = float(self.energy)
            forces = _float_array(self.forces)
        except (TypeError, ValueError) as exc:
            raise ResultError(f"energy and forces must be numeric: {exc}") from exc
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "forces", forces)
        for name in ("parameters", "environment"):
            object.__setattr__(self, name, _plain_dict(getattr(self, name), name))

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary that ``from_dict`` restores exactly."""
        data = {name: getattr(self, name) for name in self.__dataclass_fields__}
        data["input"] = self.input.to_dict()
        data["forces"] = self.forces.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalculationResult:
        """Restore a result written by ``to_dict``."""
        try:
            data = dict(data)
            data["input"] = CalculationInput.from_dict(data["input"])
            # Units are never assumed for stored data.
            data["energy_unit"], data["force_unit"]
            return cls(**data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ResultError(f"invalid stored result: {type(exc).__name__}: {exc}") from exc
