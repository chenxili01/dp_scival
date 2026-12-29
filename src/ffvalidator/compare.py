"""Store records in h5 files and compare those with the same id.

This serves two purposes: another machine, or a new version against a baseline.

    ffvalidator-compare baseline.h5 new.h5
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

from .potentials import OutputStream

# --- h5 files ---------------------------------------------------------------------------------


def write_h5(path, records, overwrite=False):
    """Add one record or a list of records to an h5 file, one group per id.

    An id that is already stored is refused, unless ``overwrite`` is set. Nothing is written if
    any record is refused or cannot be written. Records with status ERROR cannot be stored.
    """
    records = [records] if isinstance(records, dict) else list(records)
    ids = [record.get("id") for record in records]
    if None in ids or len(set(ids)) < len(ids):
        raise ValueError("records need different ids; ERROR records cannot be stored")
    path = Path(path).resolve()  # a link stays a link
    path.parent.mkdir(parents=True, exist_ok=True)
    # Work on a copy next to the file, so that a failure leaves the file as it was.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        copy = Path(directory) / path.name
        if path.exists():
            shutil.copy(path, copy)
        with h5py.File(copy, "a") as file:
            existing = [i for i in ids if i in file]
            if existing and not overwrite:
                raise FileExistsError(f"{path} already holds {existing}")
            for i in existing:
                del file[i]
            for record in records:
                _write(file, record["id"], record)
        os.replace(copy, path)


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


# --- comparison ------------------------------------------------------------------------------


def atoms_over_limit(elements, deviations, limit):
    """Text such as ``2 atoms over the limit 0.001: 1 (O) 2.0e-02, 0 (C) 1.0e-02 eV/Å``.

    Lists every atom above the limit, the largest deviation first; empty if there is none.
    """
    atoms = [int(i) for i in np.argsort(deviations)[::-1] if deviations[i] > limit]
    if not atoms:
        return ""
    listed = ", ".join(f"{i} ({elements[i]}) {deviations[i]:.1e}" for i in atoms)
    plural = "" if len(atoms) == 1 else "s"
    return f"{len(atoms)} atom{plural} over the limit {limit:g}: {listed} eV/Å"


def assert_same(reference, record, energy_limit=1e-4, force_limit=1e-3):
    """Raise ``AssertionError`` if the energy (eV) or any atomic force (eV/Å) differs too much.

    The force deviation of an atom is the length of the difference vector. Records with different
    ids (another molecule or potential name) cannot be compared and raise ``ValueError``. The error lists every atom over the force limit.
    Returns the deviations.
    """
    if reference["id"] != record["id"]:
        raise ValueError(f"different calculations: {reference['id']} and {record['id']}")
    energy = abs(record["energy"] - reference["energy"])
    forces = np.linalg.norm(np.subtract(record["forces"], reference["forces"]), axis=1)
    if not (np.isfinite(energy) and np.isfinite(forces).all()):  # NaN is never above a limit
        raise ValueError("the energy or force difference is not finite")
    atom = int(forces.argmax())
    elements = reference["input"]["molecule"]["elements"]
    text = (
        f"energy differs by {energy:.2e} eV (limit {energy_limit:g}), largest force difference "
        f"{forces[atom]:.2e} eV/Å on atom {atom} ({elements[atom]}) (limit {force_limit:g})"
    )
    if energy > energy_limit or forces[atom] > force_limit:
        over = atoms_over_limit(elements, forces, force_limit)
        text += f"; {over}" if over else ""
        raise AssertionError(text)  # like assert, but also active with python -O
    return {
        "energy": energy,
        "max_force": float(forces[atom]),
        "atom": atom,
        "element": elements[atom],
        "message": text,
    }


PROGRAMS = ("openmm", "veloxchem", "xtb-python")


def changes(reference, record):
    """What differs apart from the results, as ``({name: text}, names that a migration forbids)``."""
    found = {}
    old, new = (
        {**r["versions"], "OpenMM platform": r["precision"]["openmm_platform"]}
        for r in (reference, record)
    )
    for name in old:
        if old[name] != new.get(name):
            found[name] = f"{name} differs: {old[name]} and {new.get(name)}"
    # The definition of the potential, not the settings of the checks, determines the numbers.
    if (reference["input"]["potential"], reference["potential_code"]) != (
        record["input"]["potential"],
        record["potential_code"],
    ):
        found["potential"] = f"the definition of potential {reference['potential_name']} differs"
    return found, [name for name in found if name in (*PROGRAMS, "potential")]


def compare_records(
    references, records, energy_limit=1e-4, force_limit=1e-3, migration=False, ostream=None
):
    """Compare each reference with the record of the same id; both are ``{id: record}``.

    Changed programs, platforms and definitions of the potential are printed as warnings. With
    ``migration=True`` only the computing environment may differ: changed versions of the
    calculation programs or a changed potential are an ERROR.

    Returns ``{id: (status, message)}``. FAIL is a deviation beyond the limits, ERROR a record that
    is missing or cannot be compared.
    """
    ostream = ostream or OutputStream(sys.stdout)
    outcome, warned = {}, set()
    for i, reference in references.items():
        try:
            if i not in records:
                raise ValueError("no record with this id to compare with")
            found, forbidden = changes(reference, records[i])
            if migration and forbidden:
                raise ValueError("not a migration, " + "; ".join(found[n] for n in forbidden))
            for text in found.values():
                if text not in warned:
                    warned.add(text)
                    ostream.print_warning(text)
            deviation = assert_same(reference, records[i], energy_limit, force_limit)
            outcome[i] = ("PASS", deviation["message"])
        except AssertionError as error:
            outcome[i] = ("FAIL", str(error))
        except Exception as error:
            outcome[i] = ("ERROR", f"{type(error).__name__}: {error}")
        status, message = outcome[i]
        printer = ostream.print_error if status == "ERROR" else ostream.print_info
        printer(f"{i}: {status}, {message}")
    ostream.flush()
    return outcome


def main():
    """Command line entry point; exits with 1 unless there are records and all of them pass."""
    parser = argparse.ArgumentParser(description="Compare two h5 files record by record.")
    parser.add_argument("reference")
    parser.add_argument("new")
    parser.add_argument("--energy-limit", type=float, default=1e-4, help="eV")
    parser.add_argument("--force-limit", type=float, default=1e-3, help="eV/Å")
    parser.add_argument(
        "--migration", action="store_true", help="versions and potentials must be the same"
    )
    args = parser.parse_args()
    result = compare_records(
        read_h5(args.reference),
        read_h5(args.new),
        args.energy_limit,
        args.force_limit,
        args.migration,
    )
    if not result:
        sys.exit("no records to compare")  # printed to stderr, exit code 1
    sys.exit(any(status != "PASS" for status, _ in result.values()))
