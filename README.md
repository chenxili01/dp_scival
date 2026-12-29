# Force field validator

Validates the energy and forces of a molecular potential.

```python
from ffvalidator import ForceFieldValidator

validator = ForceFieldValidator()
validator.validate("methanol.xyz", "methanol_morse.json", scans=[(0, 1)])   # scan bond 0-1
validator.save("baseline.h5")
validator.compare("baseline.h5")
```

## Install and run

```bash
conda env create -f environment.yml
conda activate ffvalidator

python examples/example.py
jupyter notebook examples/validation.ipynb
python -m unittest discover tests
```

## Methods

| Method | Does |
|---|---|
| `validate(molecule, potential, scans)` | runs one case |
| `compute(cases)` | runs a list of cases one by one |
| `save(path)`, `load(path)` | writes and reads h5 files |
| `compare(path)` | compares with a stored baseline |
| `make_xml(molecule, path)` | writes a GAFF force field to start from |

- **Molecule:** xyz file with `charge=-1 multiplicity=1` in the comment line.
- **Potential:** JSON file, OpenMM XML file, `"xtb"`, or a Python function.
- **Scans:** two atoms for a bond, three for an angle, counted from 0.

Results are `PASS`, `FAIL`, `INCONCLUSIVE` (no clear answer) or `ERROR` (could not run).

## Checks

| Check | Tests | Applies to |
|---|---|---|
| Form | rules written in the JSON file | JSON potentials |
| Gradient | force = -dE/dx | smooth, conservative potentials |
| Invariance | moving or rotating the molecule changes nothing | potentials without external field |
| Scan | same energy minimum as GFN2-xTB | bonds and angles outside rings |

Use `external_field=True` to skip the invariance check. Limits are attributes, such as
`validator.force_limit = 1e-3`.

## Compare

```python
validator.compare("baseline.h5")                    # regression: after an update
validator.compare("baseline.h5", migration=True)    # new machine: versions must be the same
```

```bash
ffvalidator-compare old.h5 new.h5 --migration
```

Records are matched by molecule and potential name, so keep the file or function name between versions.

## Python potential

A function that returns the energy (eV) and forces (eV/Å) at the given positions (Å). Any program can be
connected this way.

```python
import numpy as np
from ffvalidator import ForceFieldValidator

LENGTHS = {"CO": 1.42, "CH": 1.10, "HO": 0.97}       # Å
K = 30.0                                             # eV/Å^2


def my_springs(info, positions):
    energy, forces = 0.0, np.zeros_like(positions)
    for i, j in info["bonds"]:
        r0 = LENGTHS["".join(sorted(info["elements"][i] + info["elements"][j]))]
        d = positions[j] - positions[i]              # from atom i to atom j
        r = np.linalg.norm(d)
        energy += K / 2 * (r - r0) ** 2
        forces[i] += K * (r - r0) * d / r            # a stretched bond pulls i towards j
        forces[j] -= K * (r - r0) * d / r
    return energy, forces                            # eV and eV/Å, shape (N, 3)


validator = ForceFieldValidator()
validator.validate("methanol.xyz", my_springs, scans=[(0, 1)])
```

`info` has the keys `elements`, `positions` (original geometry), `bonds`, `atom_types`, `charge` and `multiplicity`.

## JSON potential

OpenMM formulas with parameters by GAFF atom type, in nm, kJ/mol and radians:

```json
[
  {
    "kind": "bond",
    "form": "D*(1-exp(-a*(r-r0)))^2",
    "parameters": {"c3-oh": {"D": 350.0, "a": 18.728, "r0": 0.1423}},
    "rules": [{"at": "r0", "energy": "0", "slope": "0", "curvature": "2*D*a^2"}]
  }
]
```

- `kind`: `bond` and `nonbonded` use `r`, `angle` and `torsion` use `theta`.
- `rules` (optional): energy, slope or curvature expected at a point.
- Every bond and angle needs exactly one term.

See `examples/methanol_morse.json` for a complete file.

## Limitations

- Scans are rigid.
- `make_xml` sets all charges to zero.
- JSON has no improper torsions; use XML.
- `potential_code` holds only the source of the potential function (or class) itself. If a helper function it
  calls, a closure parameter or an attribute of the object changes, there is no warning that the definition differs.
- `versions` records xtb-python, not the underlying xtb library, so `migration=True` cannot detect a change of
  the latter.
- `validator.force_limit` applies to the checks only. Set the tolerances of a comparison with
  `compare(path, energy_limit=..., force_limit=...)`.
- Tested on macOS and Linux, not on GPUs.
