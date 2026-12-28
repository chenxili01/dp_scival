"""Validity and comparability checks shared by validators, baselines and the runner."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable

import numpy as np

from .errors import ComparabilityError, ConvergenceError, InputError, ResultError
from .interfaces import Calculator
from .models import CalculationInput, CalculationResult
from .units import ENERGY_UNIT, FORCE_UNIT, energy_factor, force_factor

DEFAULT_POSITION_TOLERANCE = 1e-8
"""Å. Allows round-off from unit conversion, not a different geometry."""


def check_result(result: CalculationResult) -> CalculationResult:
    """Return ``result`` in canonical units, or raise if it is not usable.

    Requires finite values, an ``(N, 3)`` force array, known units and complete metadata.
    """
    if not isinstance(result, CalculationResult):
        raise ResultError(f"expected a CalculationResult, got {type(result).__name__}")
    if result.converged is False:
        raise ConvergenceError(f"{result.backend} reported an unconverged calculation")
    for name in ("backend", "software_version", "energy_definition"):
        if not isinstance(getattr(result, name), str) or not getattr(result, name):
            raise ResultError(f"required metadata {name!r} is missing")
    expected = (len(result.input.symbols), 3)
    if result.forces.shape != expected:
        raise ResultError(f"forces have shape {result.forces.shape}, expected {expected}")
    if not math.isfinite(result.energy):
        raise ResultError(f"energy is {result.energy}")
    bad = np.flatnonzero(~np.isfinite(result.forces).all(axis=1))
    if bad.size:
        raise ResultError(f"forces contain NaN or Inf on atoms {bad.tolist()} (0-based)")
    e_factor = energy_factor(result.energy_unit)
    f_factor = force_factor(result.force_unit)
    if e_factor == 1.0 and f_factor == 1.0:
        return result
    return replace(
        result,
        energy=result.energy * e_factor,
        forces=result.forces * f_factor,
        energy_unit=ENERGY_UNIT,
        force_unit=FORCE_UNIT,
    )


def evaluate(calculator: Calculator, inp: CalculationInput) -> CalculationResult:
    """Run a calculation, check the result, and check that the input came back unmodified."""
    before = inp.to_dict()
    result = check_result(calculator.calculate(inp))
    after = result.input.to_dict()
    changed = [key for key in before if before[key] != after[key]]
    if changed:
        raise ResultError(f"{calculator.name} modified the calculation input: {changed}")
    return result


def _parameter_differences(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    missing = "<not set>"
    return {
        f"parameters.{key}": [a.get(key, missing), b.get(key, missing)]
        for key in sorted(a.keys() | b.keys())
        if a.get(key, missing) != b.get(key, missing)
    }


def check_comparable(
    reference: CalculationResult,
    candidate: CalculationResult,
    *,
    allowed_differences: Iterable[str] = (),
    position_tolerance: float = DEFAULT_POSITION_TOLERANCE,
) -> dict[str, list[Any]]:
    """Raise ``ComparabilityError`` unless both results describe the same intended system.

    ``allowed_differences`` may name ``backend``, ``software_version``, ``method``,
    ``parameters`` (all of them) or ``parameters.<key>``. Structure and energy definition
    must always match. Returns the permitted differences as ``{name: [reference, candidate]}``.
    """
    allowed = check_allowed_differences(allowed_differences)
    a, b = reference.input, candidate.input
    if len(a.symbols) != len(b.symbols):
        raise ComparabilityError(f"atom counts differ: {len(a.symbols)} and {len(b.symbols)}")
    for i, (sa, sb) in enumerate(zip(a.symbols, b.symbols)):
        if sa != sb:
            raise ComparabilityError(f"atom {i} (0-based) is {sa} in the reference but {sb} here")
    shift = np.linalg.norm(b.positions - a.positions, axis=1)
    worst = int(shift.argmax())
    if not shift[worst] <= position_tolerance:
        raise ComparabilityError(
            f"structures differ: atom {worst} (0-based) is displaced by {shift[worst]:.3g} Å; "
            "check geometry and atomic ordering"
        )
    if (a.cell is None) != (b.cell is None) or (
        a.cell is not None and np.abs(a.cell - b.cell).max() > position_tolerance
    ):
        raise ComparabilityError("cells differ")
    for name in ("charge", "multiplicity", "pbc", "bonds"):
        if getattr(a, name) != getattr(b, name):
            raise ComparabilityError(f"{name} differs: {getattr(a, name)} and {getattr(b, name)}")
    if reference.energy_definition != candidate.energy_definition:
        raise ComparabilityError(
            f"energy definitions differ: {reference.energy_definition!r} and "
            f"{candidate.energy_definition!r}"
        )
    differences: dict[str, list[Any]] = {}
    for name in ("backend", "software_version"):
        if getattr(reference, name) != getattr(candidate, name):
            differences[name] = [getattr(reference, name), getattr(candidate, name)]
    if a.method != b.method:
        differences["method"] = [a.method, b.method]
    # Requested parameters are compared as well: an adapter might not report all of them.
    differences |= _parameter_differences(a.parameters, b.parameters)
    differences |= _parameter_differences(reference.parameters, candidate.parameters)
    refused = {
        k: v
        for k, v in differences.items()
        if k not in allowed and not (k.startswith("parameters.") and "parameters" in allowed)
    }
    if refused:
        text = "; ".join(f"{k}: {v[0]!r} and {v[1]!r}" for k, v in refused.items())
        raise ComparabilityError(
            f"computational conditions differ ({text}); if this change is intended, "
            "name it in allowed_differences"
        )
    return differences


def check_allowed_differences(names: Iterable[str]) -> frozenset[str]:
    """Reject misspelled names, which would otherwise be ignored."""
    allowed = frozenset([names] if isinstance(names, str) else names)
    known = {"backend", "software_version", "method", "parameters"}
    unknown = sorted(n for n in allowed if n not in known and not n.startswith("parameters."))
    if unknown:
        raise InputError(f"unknown allowed_differences {unknown}; use {sorted(known)}")
    return allowed


def check_tolerance(name: str, value: float) -> float:
    """Return a tolerance as float; it must be finite and not negative."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number < 0:
        raise InputError(f"{name} must be finite and non-negative, got {value}")
    return number
