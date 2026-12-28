"""Real OpenMM and xTB calculations, run as one batch.

The baseline is created on the first run. Later runs are compared with it.
"""

from pathlib import Path

import numpy as np

from compare import compare_files
from validator import ForceFieldValidator, write_h5

here = Path(__file__).parent
methanol_scans = {
    "C-O": ((0, 1), np.linspace(1.30, 1.55, 11)),
    "C-O-H": ((0, 1, 5), np.linspace(95, 120, 11)),
}
acetate_scans = {"C-C": ((0, 1), np.linspace(1.40, 1.70, 13))}
cases = [
    {
        "name": "methanol, GAFF",
        "molecule": here / "methanol.xyz",
        "potential": here / "methanol_gaff.xml",
        "scans": methanol_scans,
    },
    {
        "name": "methanol, Morse C-O bond",
        "molecule": here / "methanol.xyz",
        "potential": here / "methanol_morse.xml",
        "scans": methanol_scans,
    },
    {
        "name": "methanol, Morse C-O bond from JSON",
        "molecule": here / "methanol.xyz",
        "potential": here / "methanol_morse.json",
        "scans": methanol_scans,
    },
    {
        "name": "acetate, GAFF",
        "molecule": here / "acetate.xyz",
        "potential": here / "acetate_gaff.xml",
        "scans": acetate_scans,
    },
    {"name": "methanol, xTB", "molecule": here / "methanol.xyz", "potential": "xtb"},
    {"name": "acetate, xTB", "molecule": here / "acetate.xyz", "potential": "xtb"},
]

records = ForceFieldValidator().compute(cases)

results = [r for r in records if r["status"] != "ERROR"]
write_h5(here / "latest.h5", results, overwrite=True)
if not (here / "baseline.h5").exists():
    write_h5(here / "baseline.h5", results)
compare_files(here / "baseline.h5", here / "latest.h5")
