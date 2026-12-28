"""Compare records with the same id: another machine, or a new version against a baseline.

    python compare.py baseline.h5 new.h5
"""

import argparse
import sys

import numpy as np

from validator import OutputStream, atoms_over_limit, read_h5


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


def compare_files(reference_path, new_path, energy_limit=1e-4, force_limit=1e-3, ostream=None):
    """Compare every record of the reference file; return ``{id: (status, message)}``.

    FAIL is a deviation beyond the limits, ERROR a record that is missing or cannot be compared.
    """
    ostream = ostream or OutputStream(sys.stdout)
    references, records = read_h5(reference_path), read_h5(new_path)
    outcome, warned = {}, set()
    for i, reference in references.items():
        try:
            if i not in records:
                raise ValueError(f"no record with this id in {new_path}")
            for name, version in reference["versions"].items():
                text = f"{name} differs: {version} and {records[i]['versions'].get(name)}"
                if records[i]["versions"].get(name) != version and text not in warned:
                    warned.add(text)
                    ostream.print_warning(text)
            deviation = assert_same(reference, records[i], energy_limit, force_limit)
            outcome[i] = ("PASS", deviation["message"])
            ostream.print_info(f"{i}: PASS, {deviation['message']}")
        except AssertionError as error:
            outcome[i] = ("FAIL", str(error))
            ostream.print_info(f"{i}: FAIL, {error}")
        except Exception as error:
            outcome[i] = ("ERROR", f"{type(error).__name__}: {error}")
            ostream.print_error(f"{i}: {type(error).__name__}: {error}")
    ostream.flush()
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two h5 files record by record.")
    parser.add_argument("reference")
    parser.add_argument("new")
    parser.add_argument("--energy-limit", type=float, default=1e-4, help="eV")
    parser.add_argument("--force-limit", type=float, default=1e-3, help="eV/Å")
    args = parser.parse_args()
    result = compare_files(args.reference, args.new, args.energy_limit, args.force_limit)
    sys.exit(any(status != "PASS" for status, _ in result.values()))
