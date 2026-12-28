# Force field validator

Validates the energy and forces that a potential gives for a molecule.

| Question | How |
|---|---|
| Does another environment give the same numbers? | `compare.py`: records with the same id |
| Is the potential scientifically sound? | `ForceFieldValidator`: gradient check and scan against xTB |
| Did an update change the results? | `compare.py` against a baseline h5 file |

A potential is an OpenMM XML file (any formula OpenMM accepts), `"xtb"`, or a Python function.

## Install and run

```bash
conda env create -f environment.yml
conda activate ffvalidator

python examples/example.py                    # OpenMM and xTB, methanol and acetate
jupyter notebook examples/validation.ipynb    # all functions, with injected errors
python -m unittest discover tests
```

## Use

```python
import numpy as np
from validator import ForceFieldValidator, write_h5, read_h5

validator = ForceFieldValidator()
records = validator.compute([                       # one case or a list, run one by one
    {
        "molecule": "examples/methanol.xyz",
        "potential": "examples/methanol_gaff.xml",
        "scans": {
            "C-O": ((0, 1), np.linspace(1.30, 1.55, 11)),      # bond, Å
            "C-O-H": ((0, 1, 5), np.linspace(95, 120, 11)),    # angle, degrees
        },
    },
    {"molecule": "examples/acetate.xyz", "potential": "xtb"},
])
write_h5("results.h5", records)
read_h5("results.h5")                               # {id: record}
```

The comment line of an xyz file sets the charge and spin: `charge=-1 multiplicity=1`.
Limits are attributes: `force_limit`, `bond_limit`, `angle_limit`, `step`.
Info, warnings and errors are printed in VeloxChem style; `validator.ostream.mute()` turns it off.

| Status | Meaning |
|---|---|
| PASS | all checks within their limits |
| FAIL | a check ran and exceeded its limit |
| INCONCLUSIVE | the energy is not smooth enough, or the scan contains no minimum |
| ERROR | the case could not be run; the next case continues |

## Compare with a baseline or another machine

```bash
python compare.py baseline.h5 new.h5 --energy-limit 1e-4 --force-limit 1e-3
```

It reports the energy difference and the atom with the largest force difference, and exits with 1
unless everything passes. In Python, `assert_same(old, new)` raises `AssertionError`.

The id, for example `CH4O_q0_m1_c3-oh-h1-h1-h1-ho_97e13816`, is formula, charge, multiplicity, atom
types and the start of a hash of the complete input: molecule, potential, scans and limits.
Different hashes mean different inputs, which are not compared. Platform and software versions are
stored but not hashed. For a Python potential only its *name* is hashed and its code is stored
beside it, so a new version of the function is compared with its old baseline. An edited XML is a
new input with a new id. `write_h5` does not replace a stored id unless `overwrite=True`.

## The checks and when they apply

**Gradient.** The force must equal the negative slope of the energy, from central differences. This
holds for smooth potentials without friction or other non-conservative forces. OpenMM derives
forces from the formula itself, so the check matters most for Python potentials.

**Scan.** A bond or angle is varied and the position of the energy minimum is compared with GFN2-xTB.
This makes sense for potentials meant to describe molecular structure, for molecules that xTB
describes well. The rest of the molecule stays rigid; bonds in rings cannot be scanned. The RMSE
between the curves is stored but not judged.

Agreement with a baseline shows that nothing changed, not that the result is right.

## Add another potential or program

Write one function. All checks, records and comparisons then work without changes:

```python
def my_program(info, positions):      # info: elements, bonds, atom_types, charge, multiplicity
    ...                               # positions in Å
    return energy, forces             # eV, eV/Å, shape (N, 3); force, not gradient

validator.compute({"molecule": "examples/methanol.xyz", "potential": my_program})
```

For a formula, edit an XML instead. `make_xml(read_molecule("my.xyz"), "my.xml")` writes a GAFF
starting point; `examples/methanol_morse.xml` replaces its harmonic C-O bond by a Morse term. Remove
the old term when you add a new one, otherwise both act. XML units are nm, kJ/mol and radians.

## Limitations

- `make_xml` sets partial charges to zero: suitable for structure, not for interactions between
  molecules. It warns about parameters that GAFF lacks and VeloxChem guesses.
- OpenMM matches atoms by element and bonds, so equivalent atoms need equal XML parameters.
- XML files with embedded Python or `<Include>` are refused. Python potentials are ordinary code: run
  only functions you trust.
- Tested on macOS arm64 only, with VeloxChem 1.0.0 / OpenMM 8.6.1 and 1.0rc4 / 8.4.
