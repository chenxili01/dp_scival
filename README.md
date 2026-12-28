# Force field validator

Checks an OpenMM potential for one molecule in two ways:

1. **Gradient:** is the force the negative slope of the potential's own energy?
2. **Scan:** along a bond or angle, is the energy minimum where xTB (GFN2) puts it?

Everything is in `validator.py`. It needs VeloxChem, OpenMM, xtb-python and NumPy.

```bash
python example.py            # methanol, harmonic and Morse C-O bond
python -m unittest           # tests
```

## Use

```python
import numpy as np
import veloxchem as vlx
from validator import make_xml, save_record, validate

molecule = vlx.Molecule.read_xyz_file("methanol.xyz")
make_xml(molecule, "my_potential.xml")      # GAFF starting point, edit as you like

record = validate(molecule, "my_potential.xml", scans={
    "C-O":   ((0, 1),    np.linspace(1.30, 1.55, 11)),   # Å
    "C-O-H": ((0, 1, 5), np.linspace(95, 120, 11)),      # degrees
})
save_record(record)                         # records/<id>.json
```

## Your own potential

The XML is the potential, so any OpenMM form works without changing the code.
`methanol_morse.xml` replaces the harmonic C-O bond by a formula:

```xml
<CustomBondForce energy="D*(1-exp(-a*(r-r0)))^2">
```

XML values are in OpenMM units (nm, kJ/mol, radians). Remove the old term when you replace it,
otherwise both act. Files with embedded Python or `<Include>` are refused.

## Results

| Status | Gradient | Scan |
|---|---|---|
| PASS | force error at most 0.001 eV/Å | minima differ by at most 0.02 Å or 3° |
| FAIL | larger | larger |
| INCONCLUSIVE | numerical slope is unreliable, e.g. the energy jumps | minimum at the end of the scan |

The record holds the molecule (elements, positions, bonds, atom types), the full XML, the scan
settings, all results, numerical precision and software versions. Its id looks like
`CH4O_q0_m1_c3-oh-h1-h1-h1-ho_6ce46b67`: formula, charge, multiplicity, atom types, and a hash of
the complete input. The same input gives the same id.

## Limits

- OpenMM derives forces from the formula itself, so the gradient check rarely fails for an XML
  potential. The scan tells more about its quality.
- Scans are rigid: the rest of the molecule is not relaxed. Bonds in rings cannot be scanned.
- Only the position of the minimum is judged. The RMSE between the curves is reported only.
- `make_xml` sets partial charges to zero, so do not use it for interactions between molecules.
- OpenMM matches atoms by element and bonds, not by name. Give equivalent atoms, such as the
  three methyl hydrogens, equal parameters.
