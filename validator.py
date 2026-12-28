"""Validate the potential of a molecule against its own energy and against xTB.

A potential is an OpenMM force field XML file, ``"xtb"``, or a Python function
``f(info, positions) -> (energy, forces)``. ``ForceFieldValidator`` runs the checks, and
``write_h5`` / ``read_h5`` store the records.
Units: Å, eV, eV/Å; angles in degrees; atom indices start at 0.
"""

import hashlib
import inspect
import io
import json
import platform
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import openmm
import veloxchem as vlx
import xtb
from openmm import app
from xtb.interface import Calculator as XTBCalculator
from xtb.libxtb import VERBOSITY_MUTED
from xtb.utils import get_method

HARTREE = 27.211386245988  # eV
BOHR = 0.529177210903  # Å
KJ_MOL = 1 / 96.48533212331  # eV


class OutputStream(vlx.OutputStream):
    """VeloxChem's output stream with an additional error printer."""

    def print_error(self, line):
        """Print an error line in the style of ``print_warning``."""
        if self.state:
            self.buffer_lines += ["*" * 11, "*  Error  * " + line, "*" * 11]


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


# --- potential --------------------------------------------------------------------------------


def make_xml(molecule, path, ostream=None):
    """Write a GAFF starting point: harmonic bonds and angles, torsions, Lennard-Jones.

    Equilibrium values come from GAFF, not from the input geometry (``eq_param=False``).
    Partial charges are zero because no RESP fit is done.
    """
    ostream = ostream or OutputStream(sys.stdout)
    generator = vlx.MMForceFieldGenerator()
    generator.ostream.mute()
    generator.eq_param = False
    generator.create_topology(molecule, resp=False)
    for terms in (generator.bonds, generator.angles, generator.dihedrals, generator.impropers):
        for atoms, term in terms.items():
            if "guessed" in str(term["comment"]).lower():
                ostream.print_warning(f"no GAFF parameters for atoms {atoms}, VeloxChem guessed them")
    ostream.flush()
    with tempfile.TemporaryDirectory() as directory:
        generator.write_openmm_files(str(Path(directory) / "molecule"), "MOL")
        text = (Path(directory) / "molecule.xml").read_text(encoding="utf-8")
    Path(path).write_text(text, encoding="utf-8")


def read_xml(path):
    """Return the XML text. Embedded Python and references to other files are refused."""
    text = Path(path).read_text(encoding="utf-8")
    for tag in ("Script", "InitializationScript", "Include"):
        if ET.fromstring(text).find(f".//{tag}") is not None:
            raise ValueError(f"{path}: <{tag}> is not allowed")
    return text


# --- energies and forces ----------------------------------------------------------------------


def xtb_potential(info, positions):
    """GFN2-xTB energy and forces; raises if the SCF fails."""
    # VeloxChem's XtbDriver ignores charge and multiplicity, so xtb is called directly.
    calculator = XTBCalculator(
        get_method("GFN2-xTB"),
        np.array([app.Element.getBySymbol(e).atomic_number for e in info["elements"]]),
        np.asarray(positions) / BOHR,
        charge=info["charge"],
        uhf=info["multiplicity"] - 1,
    )
    calculator.set_verbosity(VERBOSITY_MUTED)
    result = calculator.singlepoint()
    return result.get_energy() * HARTREE, -result.get_gradient() * HARTREE / BOHR


def openmm_potential(info, xml_text, platform_name="Reference"):
    """Return a function ``positions -> (energy, forces)`` for the potential in the XML."""
    topology = app.Topology()
    residue = topology.addResidue("MOL", topology.addChain())
    atoms = [
        topology.addAtom(f"{e}{i}", app.Element.getBySymbol(e), residue)
        for i, e in enumerate(info["elements"])
    ]
    for i, j in info["bonds"]:
        topology.addBond(atoms[i], atoms[j])
    system = app.ForceField(io.StringIO(xml_text)).createSystem(
        topology, nonbondedMethod=app.NoCutoff, rigidWater=False, removeCMMotion=False
    )
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName(platform_name),
    )

    def evaluate(positions):
        context.setPositions(np.asarray(positions) / 10)  # nm
        state = context.getState(getEnergy=True, getForces=True)
        forces = np.array(state.getForces()._value) * KJ_MOL / 10
        return state.getPotentialEnergy()._value * KJ_MOL, forces

    return evaluate


def checked(potential, atoms):
    """Wrap a potential so that unusable output raises instead of being judged."""

    def evaluate(positions):
        energy, forces = potential(positions.copy())
        energy, forces = float(energy), np.array(forces, dtype=float)
        if forces.shape != (atoms, 3):
            raise ValueError(f"forces have shape {forces.shape}, expected ({atoms}, 3)")
        if not (np.isfinite(energy) and np.isfinite(forces).all()):
            raise ValueError("the potential gives NaN or infinite values")
        return energy, forces

    return evaluate


# --- check 1: force = -gradient of the energy ---------------------------------------------------


def check_gradient(potential, geometries, limit=1e-3, step=1e-3):
    """Compare forces with central differences of the energy.

    The change of the numerical gradient between ``step`` and ``step / 2`` measures how far it
    can be trusted. If that exceeds the limit, the result is INCONCLUSIVE.
    """

    def gradient(positions, h):
        result = np.empty_like(positions)
        for index in np.ndindex(positions.shape):
            plus, minus = positions.copy(), positions.copy()
            plus[index] += h
            minus[index] -= h
            result[index] = (potential(plus)[0] - potential(minus)[0]) / (2 * h)
        return result

    deviation, uncertainty, largest_force = [], 0.0, 0.0
    for positions in geometries:
        forces = potential(positions)[1]
        numerical = gradient(positions, step)
        deviation.append(np.linalg.norm(forces + numerical, axis=1))
        change = np.linalg.norm(numerical - gradient(positions, step / 2), axis=1)
        uncertainty = max(uncertainty, float(change.max()))
        largest_force = max(largest_force, float(np.linalg.norm(forces, axis=1).max()))
    deviation = np.array(deviation)
    if uncertainty > limit:
        status = "INCONCLUSIVE"
    else:
        status = "PASS" if deviation.max() <= limit else "FAIL"
    return {
        "status": status,
        "max_deviation": float(deviation.max()),
        "atom": int(np.unravel_index(deviation.argmax(), deviation.shape)[1]),
        "numerical_uncertainty": uncertainty,
        "max_force": largest_force,
        "limit": limit,
        "geometries": len(deviation),
    }


# --- check 2: same minimum as xTB in a geometry scan --------------------------------------------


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


def make_id(data):
    """``<formula>_q<charge>_m<multiplicity>_<atom types>_<first 8 digits of the hash>``.

    Up to 20 atoms all types are listed in atom order, for larger molecules each type once.
    """
    info = data["molecule"]
    count = Counter(info["elements"])
    first = [e for e in ("C", "H") if e in count] if "C" in count else []
    order = first + sorted(count.keys() - set(first))
    formula = "".join(f"{e}{count[e] if count[e] > 1 else ''}" for e in order)
    types = info["atom_types"]
    if len(types) > 20:
        types = sorted(set(types))
    return f"{formula}_q{info['charge']}_m{info['multiplicity']}_{'-'.join(types)}_{make_hash(data)[:8]}"


class ForceFieldValidator:
    """Run the gradient and scan checks for one case or, one by one, for a list of cases.

    Instance variables
        - force_limit: largest allowed force error (eV/Å).
        - bond_limit, angle_limit: largest allowed shift of a minimum (Å, degrees).
        - step: finite difference displacement (Å).
        - platform: OpenMM platform; Reference is double precision. Not part of the id.
        - ostream: the output stream; ``validator.ostream.mute()`` silences it.
    """

    def __init__(self, ostream=None):
        self.ostream = ostream or OutputStream(sys.stdout)
        self.force_limit = 1e-3
        self.bond_limit = 0.02
        self.angle_limit = 3.0
        self.step = 1e-3
        self.platform = "Reference"

    def compute(self, cases):
        """Return the record of a case, or the list of records for a list of cases.

        A case is a dictionary with

        - ``molecule``: xyz file or VeloxChem molecule
        - ``potential``: XML file, ``"xtb"``, or function ``f(info, positions)``
        - ``scans`` (optional): name -> (atoms, values), compared with xTB
        - ``name`` (optional): label for the output

        ``record["status"]`` is PASS, FAIL, INCONCLUSIVE, or ERROR if the case could not be
        run. An ERROR never stops the remaining cases.
        """
        if isinstance(cases, dict):
            return self._run(cases)
        return [self._run(case) for case in cases]

    def _run(self, case):
        name = "unnamed case"
        self.ostream.print_blank()
        try:
            source = case["potential"]
            name = str(case.get("name") or getattr(source, "__name__", source))
            self.ostream.print_header(name)
            self.ostream.print_header("-" * len(name))
            record = {"name": name, **self._validate(case)}
            self._report(record)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            self.ostream.print_error(f"{name}: {message}")
            record = {"name": name, "status": "ERROR", "error": message}
        self.ostream.flush()
        return record

    def _validate(self, case):
        unknown = case.keys() - {"name", "molecule", "potential", "scans"}
        if unknown:
            raise ValueError(f"unknown case entries {sorted(unknown)}")
        molecule = case["molecule"]
        if isinstance(molecule, (str, Path)):
            molecule = read_molecule(molecule, self.ostream)
        info = describe(molecule)
        positions = np.array(info["positions"])
        scans = {
            name: ([int(a) for a in atoms], [float(v) for v in values])
            for name, (atoms, values) in case.get("scans", {}).items()
        }

        source, code = case["potential"], ""
        if source == "xtb":
            if scans:
                raise ValueError("a scan compares with xTB, so it cannot judge xTB itself")
            form, potential = "GFN2-xTB", lambda x: xtb_potential(info, x)
        elif callable(source):
            # The name identifies the potential; the code may change between versions.
            form = f"python:{getattr(source, '__name__', type(source).__name__)}"
            potential = lambda x: source(info, x)
            try:
                code = inspect.getsource(source)
            except (OSError, TypeError):
                self.ostream.print_warning(f"source code of {form} is not available")
        else:
            form = read_xml(source)
            potential = openmm_potential(info, form, self.platform)
        potential = checked(potential, len(positions))

        data = {
            "molecule": info,
            "potential": form,
            "scans": {name: {"atoms": a, "values": v} for name, (a, v) in scans.items()},
            "xtb_method": "GFN2-xTB",
            "step": self.step,
            "limits": {
                "force": self.force_limit,
                "bond": self.bond_limit,
                "angle": self.angle_limit,
            },
        }
        energy, forces = potential(positions)
        # Forces are large at both ends of a scan, which makes the check sensitive.
        geometries = [positions]
        for atoms, values in scans.values():
            geometries += scan_geometries(info, atoms, [values[0], values[-1]])
        checks = {"gradient": check_gradient(potential, geometries, self.force_limit, self.step)}
        for name, (atoms, values) in scans.items():
            limit = self.bond_limit if len(atoms) == 2 else self.angle_limit
            checks[f"scan {name}"] = check_scan(info, potential, atoms, values, limit)
        found = {check["status"] for check in checks.values()}
        return {
            "id": make_id(data),
            "hash": make_hash(data),
            "status": next(s for s in ("FAIL", "INCONCLUSIVE", "PASS") if s in found),
            "input": data,
            "potential_code": code,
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

    def _report(self, record):
        out = self.ostream
        out.print_info(f"id: {record['id']}")
        for name, check in record["checks"].items():
            if name == "gradient":
                text = (
                    f"force error {check['max_deviation']:.1e} eV/Å on atom {check['atom']}, "
                    f"limit {check['limit']:g}"
                )
                hint = "numerical slope is unreliable, is the energy smooth?"
            else:
                low = {k: "none" if m is None else f"{m:.3f}" for k, m in check["minimum"].items()}
                text = f"minimum {low['potential']}, xTB {low['xtb']}, limit {check['limit']:g}"
                hint = "no minimum inside the scan, widen it"
            out.print_info(f"{name}: {check['status']}, {text}")
            if check["status"] == "INCONCLUSIVE":
                out.print_warning(f"{name}: {hint}")
        out.print_info(f"status: {record['status']}")


# --- h5 files ---------------------------------------------------------------------------------


def write_h5(path, records, overwrite=False):
    """Add one record or a list of records to an h5 file, one group per id.

    An id that is already stored is refused, unless ``overwrite`` is set. Nothing is written if
    any record is refused. Records with status ERROR cannot be stored.
    """
    records = [records] if isinstance(records, dict) else list(records)
    ids = [record.get("id") for record in records]
    if None in ids or len(set(ids)) < len(ids):
        raise ValueError("records need different ids; ERROR records cannot be stored")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as file:
        existing = [i for i in ids if i in file]
        if existing and not overwrite:
            raise FileExistsError(f"{path} already holds {existing}")
        for i in existing:
            del file[i]
        for record in records:
            _write(file, record["id"], record)


def _write(group, name, value):
    if "/" in name:
        raise ValueError(f"the name {name!r} must not contain '/'")
    if isinstance(value, dict):
        subgroup = group.create_group(name, track_order=True)
        for key, item in value.items():
            _write(subgroup, key, item)
    elif value is None:
        group[name] = h5py.Empty("f")
    elif isinstance(value, list) and value and isinstance(value[0], str):
        group.create_dataset(name, data=value, dtype=h5py.string_dtype())
    else:
        group[name] = value


def read_h5(path, record_id=None):
    """Return ``{id: record}``, or one record if ``record_id`` is given."""
    with h5py.File(path, "r") as file:
        if record_id is None:
            return {name: _read(group) for name, group in file.items()}
        if record_id not in file:
            raise KeyError(f"{path} has no record {record_id}; it holds {list(file)}")
        return _read(file[record_id])


def _read(node):
    if isinstance(node, h5py.Group):
        return {name: _read(item) for name, item in node.items()}
    if node.shape is None:
        return None
    value = node.asstr()[()] if h5py.check_string_dtype(node.dtype) else node[()]
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value
