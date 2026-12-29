"""Validate the potential of a molecule against its own energy and against xTB.

``ForceFieldValidator`` is the entry point to all three modules::

    validator = ForceFieldValidator()
    validator.validate("methanol.xyz", "methanol_morse.json", scans=[(0, 1)])
    validator.save("baseline.h5")
    validator.compare("baseline.h5")

The accepted potentials are described in ``potentials.py``.
Units: Å, eV, eV/Å; angles in degrees; atom indices start at 0.
"""

import functools
import hashlib
import json
import platform
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import openmm
import veloxchem as vlx
import xtb

from .compare import atoms_over_limit, compare_records, read_h5, write_h5
from .potentials import OutputStream, load_potential, make_xml, potential_name, xtb_potential

# --- molecule ---------------------------------------------------------------------------------


def read_molecule(path, ostream=None):
    """Read an xyz file whose comment line holds ``charge=<int> multiplicity=<int>``."""
    # VeloxChem ignores the comment line, so the two values are set here.
    molecule = vlx.Molecule.read_xyz_file(str(path))
    comment = Path(path).read_text(encoding="utf-8").splitlines()[1]
    for name, default in (("charge", 0), ("multiplicity", 1)):
        match = re.search(rf"\b{name}\s*=\s*([+-]?\d+)\b", comment)
        if match is None and ostream is not None:
            ostream.print_warning(f"{path}: no {name} in the comment line, using {default}")
        getattr(molecule, f"set_{name}")(int(match[1]) if match else default)
    if not molecule.check_multiplicity():
        raise ValueError(f"{path}: this charge and multiplicity do not fit the electron count")
    return molecule


def atom_types(molecule):
    """GAFF atom types from VeloxChem."""
    identifier = vlx.AtomTypeIdentifier()
    identifier.ostream.mute()
    return [t.strip() for t in identifier.generate_gaff_atomtypes(molecule)]


def describe(molecule):
    """Elements, positions, connectivity, atom types, charge and multiplicity as plain data."""
    bonds = np.argwhere(np.triu(molecule.get_connectivity_matrix()))
    return {
        "elements": list(molecule.get_labels()),
        "positions": (molecule.get_coordinates_in_angstrom().round(8) + 0.0).tolist(),
        "bonds": bonds.tolist(),
        "atom_types": atom_types(molecule),
        "charge": int(molecule.get_charge()),
        "multiplicity": int(molecule.get_multiplicity()),
    }


# --- check 1: force = -gradient of the energy ---------------------------------------------------


def check_gradient(potential, geometries, limit=1e-3, step=1e-3):
    """Compare forces with central differences of the energy.

    The error of central differences is proportional to ``step**2``, so the uncertainty of the
    numerical gradient D is ``u = 4/3 |D(step) - D(step / 2)|``. At a kink D averages the slopes
    of both sides, so half of the slope jump is added to u. It is ``2 C(step / 2) - C(step)`` with
    ``C(h) = [E(x + h) + E(x - h) - 2 E(x)] / h``, which vanishes for smooth energies.

    With the deviation r of an atom, the result is FAIL if ``r - u > limit`` for any atom, PASS if
    ``r + u <= limit`` for all atoms, and INCONCLUSIVE otherwise.
    """

    def differences(positions, energy, h):
        """Return D and C."""
        first, second = np.empty_like(positions), np.empty_like(positions)
        for index in np.ndindex(positions.shape):
            plus, minus = positions.copy(), positions.copy()
            plus[index] += h
            minus[index] -= h
            above, below = potential(plus)[0], potential(minus)[0]
            first[index] = (above - below) / (2 * h)
            second[index] = ((above - energy) + (below - energy)) / h
        return first, second

    deviation, uncertainty, largest_force = [], [], 0.0
    for positions in geometries:
        energy, forces = potential(positions)
        numerical, second = differences(positions, energy, step)
        numerical_half, second_half = differences(positions, energy, step / 2)
        deviation.append(np.linalg.norm(forces + numerical, axis=1))
        error = 4 / 3 * abs(numerical - numerical_half) + abs(2 * second_half - second) / 2
        uncertainty.append(np.linalg.norm(error, axis=1))
        largest_force = max(largest_force, float(np.linalg.norm(forces, axis=1).max()))
    deviation, uncertainty = np.array(deviation), np.array(uncertainty)
    if (deviation - uncertainty > limit).any():
        status = "FAIL"
    else:
        status = "PASS" if (deviation + uncertainty <= limit).all() else "INCONCLUSIVE"
    return {
        "status": status,
        "max_deviation": float(deviation.max()),
        "atom": int(np.unravel_index(deviation.argmax(), deviation.shape)[1]),
        "deviation_per_atom": deviation.max(axis=0).tolist(),  # worst geometry of each atom
        "numerical_uncertainty": float(uncertainty.max()),
        "max_force": largest_force,
        "limit": limit,
        "geometries": len(deviation),
    }


# --- check 2: isolated molecule ------------------------------------------------------------------


def check_invariance(potential, positions, energy_limit=1e-5, force_limit=1e-3):
    """Move and rotate the whole molecule: the energy stays, the forces rotate with it.

    This follows from the symmetry of empty space and needs no reference. It does not apply to
    potentials with an external field or with atoms tied to fixed positions.
    """
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    cross = np.cross(np.eye(3), -axis)
    angle = np.radians(40)
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    energy, forces = potential(positions)
    centre = positions.mean(axis=0)
    moves = {
        "translation": (positions + [1.3, -0.7, 2.1], forces),
        "rotation": ((positions - centre) @ rotation.T + centre, forces @ rotation.T),
    }
    changes = {}
    for name, (moved, expected) in moves.items():
        new_energy, new_forces = potential(moved)
        changes[name] = {
            "energy": abs(new_energy - energy),
            "force_per_atom": np.linalg.norm(new_forces - expected, axis=1).tolist(),
        }
    broken = [
        name
        for name, change in changes.items()
        if change["energy"] > energy_limit or max(change["force_per_atom"]) > force_limit
    ]
    return {
        "status": "FAIL" if broken else "PASS",
        "broken": broken,
        "changes": changes,
        "energy_limit": energy_limit,
        "limit": force_limit,
    }


# --- check 3: same minimum as xTB in a geometry scan --------------------------------------------


def scan_geometries(info, atoms, values):
    """Set a bond ``(i, j)`` in Å or an angle ``(i, j, k)`` in degrees to each value.

    Everything on the side of the last atom moves rigidly; the rest stays in place.
    """
    x = np.array(info["positions"])
    fixed, last = atoms[-2], atoms[-1]
    steps = [set(pair) for pair in zip(atoms, atoms[1:])]
    bonds = [set(b) for b in info["bonds"]]
    if len(atoms) not in (2, 3) or any(s not in bonds for s in steps):
        raise ValueError(f"{atoms} is not a bond or angle of this molecule")
    moving = {last}
    while True:
        reached = {a for b in bonds if b != {fixed, last} and b & moving for a in b}
        if reached <= moving:
            break
        moving |= reached
    if fixed in moving:
        raise ValueError(f"cannot scan {atoms}: the bond {fixed}-{last} is part of a ring")
    moving = sorted(moving)

    axis = x[last] - x[fixed]
    length = np.linalg.norm(axis)
    if len(atoms) == 3:
        arm = x[atoms[0]] - x[fixed]
        normal = np.cross(arm, axis)
        if np.linalg.norm(normal) < 1e-6 * np.linalg.norm(arm) * length:
            raise ValueError(f"cannot scan {atoms}: the angle is linear")
        normal /= np.linalg.norm(normal)
        start = np.arccos(arm @ axis / np.linalg.norm(arm) / length)
    geometries = []
    for value in values:
        y = x.copy()
        if len(atoms) == 2:
            y[moving] += (value - length) * axis / length
        else:  # Rodrigues rotation about the normal of the angle
            t, r = np.radians(value) - start, x[moving] - x[fixed]
            y[moving] = (
                x[fixed]
                + r * np.cos(t)
                + np.cross(normal, r) * np.sin(t)
                + np.outer(r @ normal, normal) * (1 - np.cos(t))
            )
        geometries.append(y)
    return geometries


def default_scan(info, atoms):
    """Eleven values around the present geometry: 0.15 Å or 15 degrees to each side."""
    x = np.array(info["positions"])
    if len(atoms) == 2:
        centre, width = round(float(np.linalg.norm(x[atoms[0]] - x[atoms[1]])), 2), 0.15
    else:
        a, b = x[atoms[0]] - x[atoms[1]], x[atoms[2]] - x[atoms[1]]
        cosine = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        centre, width = round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))), 15.0
    # Rounded, so that every machine gets the same values and therefore the same id.
    return np.linspace(centre - width, centre + width, 11).round(6)


def prepare_scans(info, scans):
    """Return ``{name: (atoms, values)}`` for all accepted ways to ask for scans."""
    if not isinstance(scans, dict):
        scans = {
            "-".join(f"{info['elements'][a]}{a}" for a in atoms): (atoms, None)
            for atoms in scans or ()
        }
    prepared = {}
    for name, (atoms, values) in scans.items():
        atoms = [int(a) for a in atoms]
        if len(atoms) not in (2, 3):
            raise ValueError(f"scan {name}: give two atoms for a bond or three for an angle")
        values = default_scan(info, atoms) if values is None else values
        prepared[name] = (atoms, [float(value) for value in values])
    return prepared


def find_minimum(values, energies):
    """Position of the lowest energy, refined by a parabola; None if at the end of the scan."""
    i = int(np.argmin(energies))
    if i in (0, len(values) - 1):
        return None
    a, b, _ = np.polyfit(values[i - 1 : i + 2] - values[i], energies[i - 1 : i + 2], 2)
    return float(values[i] - b / (2 * a)) if a > 0 else float(values[i])


def check_scan(info, potential, atoms, values, limit):
    """Compare the minimum of the potential with that of xTB along one bond or angle."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or (np.diff(values) <= 0).any():
        raise ValueError("a scan needs at least three increasing values")
    geometries = scan_geometries(info, atoms, values)
    curves = {
        "potential": np.array([potential(g)[0] for g in geometries]),
        "xtb": np.array([xtb_potential(info, g)[0] for g in geometries]),
    }
    minima = {name: find_minimum(values, e) for name, e in curves.items()}
    found = None not in minima.values()
    difference = minima["potential"] - minima["xtb"] if found else None
    # The two energies have different zeros: compare them relative to their lowest points.
    relative = {name: e - e.min() for name, e in curves.items()}
    if not found:
        status = "INCONCLUSIVE"  # widen the scan
    else:
        status = "PASS" if abs(difference) <= limit else "FAIL"
    return {
        "status": status,
        "minimum": minima,
        "difference": difference,
        "limit": limit,
        "relative_energy_rmse": float(
            np.sqrt(np.mean((relative["potential"] - relative["xtb"]) ** 2))
        ),
        "relative_energy": {name: e.tolist() for name, e in relative.items()},
    }


# --- record -----------------------------------------------------------------------------------


def make_hash(data):
    """SHA-256 of the complete input."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def make_id(info, potential):
    """``<formula>_q<charge>_m<multiplicity>_<atom types>_<potential name>_<molecule hash>``.

    The id names a calculation, so that a changed version of a potential finds its baseline. The
    definition of the potential is part of ``record["hash"]`` only. Up to 20 atoms all types are
    listed in atom order, for larger molecules each type once.
    """
    count = Counter(info["elements"])
    first = [e for e in ("C", "H") if e in count] if "C" in count else []
    order = first + sorted(count.keys() - set(first))
    formula = "".join(f"{e}{count[e] if count[e] > 1 else ''}" for e in order)
    types = info["atom_types"]
    if len(types) > 20:
        types = sorted(set(types))
    parts = [formula, f"q{info['charge']}", f"m{info['multiplicity']}", "-".join(types)]
    return "_".join([*parts, potential, make_hash(info)[:8]])


def _title(molecule, potential):
    """Default name of a case, such as ``methanol.xyz, xtb``."""
    is_path = isinstance(molecule, (str, Path))
    first = Path(molecule).name if is_path else "".join(molecule.get_labels())
    return f"{first}, {potential_name(potential)}"


class ForceFieldValidator:
    """Validate potentials, store the records and compare them.

    Checks: rules of a JSON form, force against energy gradient, invariance when the molecule is
    moved or rotated, and optionally energy minima against xTB.

    Methods
        - validate: run one case.
        - compute: run a list of cases, one by one.
        - save, load: write the records to an h5 file, read a file.
        - compare: compare the records with an h5 file.
        - make_xml: write a GAFF starting point for a molecule.

    Instance variables
        - force_limit: largest allowed force error (eV/Å).
        - energy_limit: largest allowed energy change when the molecule is moved (eV).
        - bond_limit, angle_limit: largest allowed shift of a minimum (Å, degrees).
        - step: finite difference displacement (Å).
        - platform: OpenMM platform; Reference is double precision. Not part of the id.
        - ostream: the output stream; ``validator.ostream.mute()`` silences it.
        - records: all results so far; repeating a case replaces its record.
    """

    def __init__(self, ostream=None):
        self.ostream = ostream or OutputStream(sys.stdout)
        self.force_limit = 1e-3
        self.energy_limit = 1e-5
        self.bond_limit = 0.02
        self.angle_limit = 3.0
        self.step = 1e-3
        self.platform = "Reference"
        self.records = []

    def validate(self, molecule, potential, scans=None, name=None, external_field=False):
        """Run one case and return its record; see ``compute`` for the arguments."""
        return self.compute(
            {
                "molecule": molecule,
                "potential": potential,
                "scans": scans,
                "name": name,
                "external_field": external_field,
            }
        )

    def compute(self, cases):
        """Return the record of a case, or the list of records for a list of cases.

        A case is a dictionary with

        - ``molecule``: xyz file or VeloxChem molecule
        - ``potential``: JSON or XML file, ``"xtb"``, or function ``f(info, positions)``
        - ``scans`` (optional): bonds and angles to compare with xTB, either as a list of atom
          tuples such as ``[(0, 1), (0, 1, 5)]``, or with a chosen range as
          ``{"C-O": ((0, 1), values)}``
        - ``name`` (optional): label for the output
        - ``external_field`` (optional): True if the potential is meant to depend on the position
          or orientation of the molecule; this skips the invariance check

        ``record["status"]`` is PASS, FAIL, INCONCLUSIVE, or ERROR if the case could not be
        run. An ERROR never stops the remaining cases.
        """
        if isinstance(cases, dict):
            return self._run(cases)
        return [self._run(case) for case in cases]

    def save(self, path, overwrite=False, allow_failed=False):
        """Write all records to an h5 file.

        A baseline must be validated: records that did not PASS are refused, unless
        ``allow_failed`` is set. Stored ids are only replaced with ``overwrite``.
        """
        records = list(self._usable().values())
        failed = [f"{r['name']} ({r['status']})" for r in records if r["status"] != "PASS"]
        if failed and not allow_failed:
            raise ValueError(f"nothing saved, these did not pass: {', '.join(failed)}")
        write_h5(path, records, overwrite)

    def load(self, path):
        """Return the records of an h5 file as ``{id: record}``."""
        return read_h5(path)

    def compare(self, path, energy_limit=1e-4, force_limit=1e-3, migration=False):
        """Compare all records with those stored in an h5 file.

        With ``migration=True`` only the computing environment may differ, not the program
        versions or the potential.
        Returns ``{id: (status, message)}``; limits are in eV and eV/Å. Cases that could not be
        run have no id and are listed as ERROR under their name.
        """
        stored, records = read_h5(path), self._usable()
        outcome = compare_records(
            {i: stored[i] for i in records if i in stored},
            records,
            energy_limit,
            force_limit,
            migration,
            self.ostream,
        )
        for i in records.keys() - stored.keys():
            outcome[i] = ("ERROR", f"{path} has no record with this id")
            self.ostream.print_error(f"{i}: {outcome[i][1]}")
        for record in self.records:
            if record["status"] == "ERROR":
                outcome[record["name"]] = ("ERROR", record["error"])
                self.ostream.print_error(f"{record['name']}: {record['error']}")
        for i in sorted(stored.keys() - records.keys()):
            self.ostream.print_warning(f"{i}: in {path}, but there is no result to compare")
        self.ostream.flush()
        return outcome

    def make_xml(self, molecule, path):
        """Write a GAFF force field for a molecule (xyz file or VeloxChem molecule)."""
        make_xml(self._molecule(molecule), path, self.ostream)

    def _molecule(self, molecule):
        is_path = isinstance(molecule, (str, Path))
        return read_molecule(molecule, self.ostream) if is_path else molecule

    def _usable(self):
        errors = [r["name"] for r in self.records if r["status"] == "ERROR"]
        if errors:
            self.ostream.print_warning(f"left out because of errors: {', '.join(errors)}")
            self.ostream.flush()
        return {r["id"]: r for r in self.records if r["status"] != "ERROR"}

    def _run(self, case):
        name = "unnamed case"
        self.ostream.print_blank()
        try:
            name = case.get("name") or _title(case["molecule"], case["potential"])
            self.ostream.print_header(name)
            self.ostream.print_header("-" * len(name))
            record = {"name": name, **self._validate(case)}
            self._report(record)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            self.ostream.print_error(f"{name}: {message}")
            record = {"name": name, "status": "ERROR", "error": message}
        for old in self.records:
            if "id" in record and old.get("id") == record["id"]:
                if any(old[key] != record[key] for key in ("hash", "potential_code")):
                    self.ostream.print_warning(
                        "replaces a record with the same id but other input or code"
                    )
        self.ostream.flush()
        self.records = [
            old
            for old in self.records
            if not (
                old["name"] == name if old["status"] == "ERROR" else old["id"] == record.get("id")
            )
        ]
        self.records.append(record)
        return record

    def _validate(self, case):
        unknown = case.keys() - {"name", "molecule", "potential", "scans", "external_field"}
        if unknown:
            raise ValueError(f"unknown case entries {sorted(unknown)}")
        source = case["potential"]
        unnamed = isinstance(source, functools.partial) and not hasattr(source, "__name__")
        if unnamed or potential_name(source) == "<lambda>":
            raise ValueError(
                "a lambda or partial has no name for the id, use a function with a name (def)"
            )
        info = describe(self._molecule(case["molecule"]))
        positions = np.array(info["positions"])
        scans = prepare_scans(info, case.get("scans"))
        if case["potential"] == "xtb" and scans:
            raise ValueError("a scan compares with xTB, so it cannot judge xTB itself")
        loaded = load_potential(case["potential"], info, self.platform, self.ostream)
        potential = loaded["evaluate"]

        data = {
            "molecule": info,
            "potential": loaded["form"],
            "scans": {name: {"atoms": a, "values": v} for name, (a, v) in scans.items()},
            "xtb_method": "GFN2-xTB",
            "external_field": bool(case.get("external_field")),
            "step": self.step,
            "limits": {
                "force": self.force_limit,
                "energy": self.energy_limit,
                "bond": self.bond_limit,
                "angle": self.angle_limit,
            },
        }
        energy, forces = potential(positions)
        # Forces are large at both ends of a scan, which makes the check sensitive.
        geometries = [positions]
        for atoms, values in scans.values():
            geometries += scan_geometries(info, atoms, [values[0], values[-1]])
        checks = {}
        if loaded["form_check"]:
            checks["form"] = loaded["form_check"]
        checks["gradient"] = check_gradient(potential, geometries, self.force_limit, self.step)
        checks["invariance"] = (
            {"status": "SKIP"}
            if data["external_field"]
            else check_invariance(potential, positions, self.energy_limit, self.force_limit)
        )
        for name, (atoms, values) in scans.items():
            limit = self.bond_limit if len(atoms) == 2 else self.angle_limit
            checks[f"scan {name}"] = check_scan(info, potential, atoms, values, limit)
        found = {check["status"] for check in checks.values()}
        return {
            "id": make_id(info, potential_name(case["potential"])),
            "hash": make_hash(data),
            "status": next(s for s in ("FAIL", "INCONCLUSIVE", "PASS") if s in found),
            "input": data,
            "potential_name": potential_name(case["potential"]),
            "potential_code": loaded["code"],
            "energy": energy,
            "forces": forces.tolist(),
            "xtb_energy": xtb_potential(info, positions)[0],
            "checks": checks,
            "units": {"length": "Å", "energy": "eV", "force": "eV/Å", "angle": "degree"},
            "precision": {
                "float": "64 bit",
                "openmm_platform": self.platform,
                "xtb_accuracy": 1.0,
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "openmm": openmm.Platform.getOpenMMVersion(),
                "veloxchem": vlx.__version__,
                "xtb-python": xtb.__version__,
                "system": f"{platform.system()} {platform.machine()}",
            },
        }

    @staticmethod
    def _describe_invariance(elements, check):
        if check["status"] == "SKIP":
            return "the potential has an external field"
        if check["status"] == "PASS":
            return "same energy and forces after moving and rotating the molecule"
        texts = []
        for name in check["broken"]:
            change = check["changes"][name]
            over = atoms_over_limit(elements, change["force_per_atom"], check["limit"])
            text = f"{name} changes the energy by {change['energy']:.1e} eV"
            texts.append(f"{text}, {over}" if over else text)
        return "; ".join(texts)

    def _report(self, record):
        out = self.ostream
        out.print_info(f"id: {record['id']}")
        elements = record["input"]["molecule"]["elements"]
        for name, check in record["checks"].items():
            hint = ""
            if name == "form":
                text = "; ".join(check["failed"]) or f"{check['rules']} rules hold"
            elif name == "gradient":
                text = (
                    f"force error {check['max_deviation']:.1e} eV/Å on atom {check['atom']} "
                    f"({elements[check['atom']]}), limit {check['limit']:g}"
                )
                if check["status"] == "FAIL":
                    text = atoms_over_limit(elements, check["deviation_per_atom"], check["limit"])
                hint = "numerical slope is unreliable, is the energy smooth?"
            elif name == "invariance":
                text = self._describe_invariance(elements, check)
            else:
                low = {k: "none" if m is None else f"{m:.3f}" for k, m in check["minimum"].items()}
                text = f"minimum {low['potential']}, xTB {low['xtb']}, limit {check['limit']:g}"
                hint = "no minimum inside the scan, widen it"
            out.print_info(f"{name}: {check['status']}, {text}")
            if check["status"] == "INCONCLUSIVE":
                out.print_warning(f"{name}: {hint}")
        out.print_info(f"status: {record['status']}")
