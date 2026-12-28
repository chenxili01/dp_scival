"""Methanol with two potentials: GAFF (harmonic) and the same with a Morse C-O bond."""

import numpy as np
import veloxchem as vlx

from validator import save_record, validate

# methanol_gaff.xml was written by validator.make_xml(methanol, "methanol_gaff.xml").
# methanol_morse.xml is a copy in which the C-O bond was edited by hand.
methanol = vlx.Molecule.read_xyz_file("methanol.xyz")
scans = {
    "C-O": ((0, 1), np.linspace(1.30, 1.55, 11)),
    "C-O-H": ((0, 1, 5), np.linspace(95, 120, 11)),
}

for xml in ("methanol_gaff.xml", "methanol_morse.xml"):
    record = validate(methanol, xml, scans)
    path = save_record(record, overwrite=True)
    print(f"\n{xml}\n  record    {path}")
    check = record["output"]["gradient_check"]
    print(
        f"  gradient  {check['status']}  force error {check['max_deviation']:.1e} eV/Å "
        f"(largest force {check['max_force']:.1f})"
    )
    for name, check in record["output"]["scan_checks"].items():
        low = check["minimum"]
        print(
            f"  {name:<9} {check['status']}  minimum OpenMM {low['openmm']:.3f}, "
            f"xTB {low['xtb']:.3f}, limit {check['limit']}; "
            f"curve RMSE {check['relative_energy_rmse']:.3f} eV"
        )
