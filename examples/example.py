"""Minimal use: validate with real OpenMM and xTB calculations, compare with a stored baseline."""

import os
from pathlib import Path

from ffvalidator import ForceFieldValidator

os.chdir(Path(__file__).parent)

validator = ForceFieldValidator()
validator.validate("methanol.xyz", "methanol_morse.json", scans=[(0, 1), (0, 1, 5)])
validator.validate("acetate.xyz", "acetate_gaff.xml", scans=[(0, 1)])
validator.validate("methanol.xyz", "xtb")

# baseline.h5 was written by validator.save("baseline.h5")
validator.compare("baseline.h5")
