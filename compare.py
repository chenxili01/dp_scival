"""Store records in h5 files and compare those with the same id.

This serves two purposes: another machine, or a new version against a baseline.

    python compare.py baseline.h5 new.h5
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

from potentials import OutputStream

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

    The force deviation of an atom is the length of the difference vector. Different inputs
    cannot be compared and raise ``ValueError``. The error lists every atom over the force limit.
    Returns the deviations.
    """
    if reference["hash"] != record["hash"]:
        raise ValueError(f"different inputs: {reference['id']} and {record['id']}")
    energy = abs(record["energy"] - reference["energy"])
    forces = np.linalg.norm(np.subtract(record["forces"], reference["forces"]), axis=1)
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


def compare_records(references, records, energy_limit=1e-4, force_limit=1e-3, ostream=None):
    """Compare each reference with the record of the same id; both are ``{id: record}``.

    Returns ``{id: (status, message)}``. FAIL is a deviation beyond the limits, ERROR a record that
    is missing or cannot be compared.
    """
    ostream = ostream or OutputStream(sys.stdout)
    outcome, warned = {}, set()
    for i, reference in references.items():
        try:
            if i not in records:
                raise ValueError("no record with this id to compare with")
            for name, version in reference["versions"].items():
                text = f"{name} differs: {version} and {records[i]['versions'].get(name)}"
                if records[i]["versions"].get(name) != version and text not in warned:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two h5 files record by record.")
    parser.add_argument("reference")
    parser.add_argument("new")
    parser.add_argument("--energy-limit", type=float, default=1e-4, help="eV")
    parser.add_argument("--force-limit", type=float, default=1e-3, help="eV/Å")
    args = parser.parse_args()
    result = compare_records(
        read_h5(args.reference), read_h5(args.new), args.energy_limit, args.force_limit
    )
    sys.exit(any(status != "PASS" for status, _ in result.values()))
