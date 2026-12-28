# Force field validator

Validates the energy and forces that a potential gives for a molecule.

```python
from ffvalidator import ForceFieldValidator

validator = ForceFieldValidator()
validator.validate("methanol.xyz", "methanol_morse.json", scans=[(0, 1)])   # scan bond 0-1
validator.save("baseline.h5")
validator.compare("baseline.h5")      # later, or on another machine
```

A potential is a JSON file with OpenMM formulas, an OpenMM XML file, `"xtb"`, or a Python function.

## Install and run

```bash
conda env create -f environment.yml
conda activate ffvalidator

python examples/example.py                    # minimal use
jupyter notebook examples/validation.ipynb    # all functions, with errors put in on purpose
python -m unittest discover tests
```

## The class

The code is in `src/ffvalidator/`.

| Method | Does | Module behind it |
|---|---|---|
| `validate(molecule, potential, scans, name, external_field)` | runs one case and returns its record | `validator.py`, `potentials.py` |
| `compute(cases)` | runs a list of cases one by one | `validator.py` |
| `save(path)`, `load(path)` | writes all records to an h5 file, reads a file | `compare.py` |
| `compare(path)` | compares all records with an h5 file | `compare.py` |
| `make_xml(molecule, path)` | writes a GAFF starting point | `potentials.py` |

```python
validator.compute([
    {"molecule": "methanol.xyz", "potential": "xtb"},
    {"molecule": "acetate.xyz", "potential": "acetate_gaff.xml", "scans": [(0, 1)]},
])
```

**Scans** name two atoms for a bond or three for an angle, numbered from 0. The range is 0.15 Å or 15° to
each side of the input geometry. For another range use `scans={"C-O": ((0, 1), values)}`.

**Molecules** are xyz files whose comment line holds `charge=-1 multiplicity=1`, or VeloxChem molecules.

**Settings** are attributes: `force_limit`, `energy_limit`, `bond_limit`, `angle_limit`, `step`, `platform`. Output is in
VeloxChem style; `validator.ostream.mute()` turns it off.

| Status | Meaning |
|---|---|
| PASS | all checks within their limits |
| FAIL | a check ran and exceeded its limit |
| INCONCLUSIVE | the energy is not smooth enough, or the scan contains no minimum |
| ERROR | the case could not be run; the next case continues |

## Compare with a baseline or another machine

`validator.compare(path)` compares the records of this session. Two files are compared with

```bash
ffvalidator-compare baseline.h5 new.h5 --energy-limit 1e-4 --force-limit 1e-3
```

It reports the energy difference and the atom with the largest force difference, lists every atom over
the force limit, and exits with 1 unless everything passes. In Python, `assert_same(old, new)` raises
`AssertionError`.

Records are matched by id, for example `CH4O_q0_m1_c3-oh-h1-h1-h1-ho_methanol_morse_a8d22a11`: formula,
charge, multiplicity, atom types, name of the potential (file or function), and a hash of the molecule.
A potential that is rewritten or changed under the same name is therefore compared with its old
baseline, and a warning says that its definition differs. `record["hash"]` covers the complete input.

- **Migration:** `compare(path, migration=True)` or `--migration`. Only the environment may differ; other
  versions of OpenMM, VeloxChem or xtb-python, or a changed potential, are an ERROR.
- **Regression:** without it, such changes are printed as warnings and the numbers decide.

`save` refuses records that did not PASS unless `allow_failed=True`, and does not replace a stored id
unless `overwrite=True`.

## The checks and when they apply

The first three need no reference result, which suits new potentials.

**Form** (JSON only). The rules written in the file must hold, see below.

**Gradient.** A failure lists every atom over the limit, numbered from 0. The force must equal the negative slope of the energy, from central differences. This
holds for smooth potentials without friction or other non-conservative forces. OpenMM derives
forces from the formula itself, so the check matters most for Python potentials.

**Invariance.** The molecule is moved and rotated. Its energy must not change and its forces must rotate
with it. This needs no reference and holds for every isolated molecule. For a potential with a real
external field or fixed positions, use `external_field=True` to skip it.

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

validator.validate("methanol.xyz", my_program)
```

## Write a potential form in JSON

A list of terms, each with an OpenMM formula and parameters by GAFF atom type. The variable is `r`
for bonds and nonbonded pairs, `theta` for angles and torsions. Units are nm, kJ/mol and radians.

```json
[
  {
    "kind": "bond",
    "form": "D*(1-exp(-a*(r-r0)))^2",
    "parameters": {"c3-oh": {"D": 350.0, "a": 18.728, "r0": 0.1423}},
    "rules": [
      {"at": "r0", "energy": "0", "slope": "0", "curvature": "2*D*a^2"},
      {"at": "r0+2", "energy": "D", "slope": "0"}
    ]
  }
]
```

- `kind` is `bond`, `angle`, `torsion` or `nonbonded`. Several terms of one kind can use different
  formulas, for example Morse for one bond and harmonic for the others.
- `rules` are optional and yours to define: the energy, slope or curvature that the formula must have
  at a point. Every entry is a number or a formula of the parameters. A broken rule is a FAIL.
- Each bond and angle of the molecule must be covered exactly once, otherwise the case is an ERROR.
  Missing torsions, missing nonbonded types and unused parameters give a warning.
- Nonbonded formulas use `sigma1`, `sigma2` and so on for the two atoms. Pairs closer than three bonds are
  left out, and pairs three bonds apart are multiplied by `scale14` (default 1).

`examples/methanol_gaff.json` and `methanol_morse.json` are complete and give the same energies as the
XML files of the same name.

## Use an OpenMM XML

`validator.make_xml("my.xyz", "my.xml")` writes a GAFF starting point. Edit it as you like, but remove the
old term when you add a new one, otherwise both act.

## Limitations

- `make_xml` sets partial charges to zero: suitable for structure, not for interactions between
  molecules. It warns about parameters that GAFF lacks and VeloxChem guesses.
- OpenMM matches atoms by element and bonds, so equivalent atoms need equal XML parameters.
- JSON potentials have no improper torsions and no wildcard atom types; use an XML for these.
- XML files with embedded Python or `<Include>` are refused. Python potentials are ordinary code: run
  only functions you trust.
- Tested on macOS arm64 (VeloxChem 1.0.0 / OpenMM 8.6.1 and 1.0rc4 / 8.4) and Ubuntu 24.04 x86_64
  (1.0.0 / 8.6.1), on the OpenMM platforms Reference and CPU. GPUs are not tested.
