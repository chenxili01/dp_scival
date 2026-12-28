"""Run with ``python -m unittest``. All energies come from real xTB and OpenMM calculations."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import veloxchem as vlx

import validator as v

METHANOL = vlx.Molecule.read_xyz_file("methanol.xyz")
INFO = v.describe(METHANOL)
X = np.array(INFO["positions"])
GAFF = Path("methanol_gaff.xml").read_text(encoding="utf-8")
CO_LENGTH = 'class2="2_MOL" length="0.1423"'
SCANS = {"C-O": ((0, 1), np.linspace(1.30, 1.55, 11))}

H2_INFO = {"elements": ["H", "H"], "bonds": [[0, 1]]}
H2_XML = """<ForceField>
<AtomTypes><Type name="h" class="h" element="H" mass="1"/></AtomTypes>
<Residues><Residue name="H2"><Atom name="A" type="h"/><Atom name="B" type="h"/>
<Bond atomName1="A" atomName2="B"/></Residue></Residues>
<CustomBondForce energy="{}"><Bond class1="h" class2="h"/></CustomBondForce></ForceField>"""


def h2(formula):
    return v.openmm_potential(H2_INFO, H2_XML.format(formula))


class Energies(unittest.TestCase):
    def test_xtb_matches_published_energy(self):
        # SiH4 with GFN2-xTB, from the tblite documentation: -3.7632337506836944 Hartree.
        d = 1.617683897558 * v.BOHR
        silane = {"elements": ["Si", "H", "H", "H", "H"], "charge": 0, "multiplicity": 1}
        x = [[0, 0, 0], [d, d, -d], [-d, -d, -d], [d, -d, d], [-d, d, d]]
        self.assertAlmostEqual(v.xtb_energy(silane, x), -3.7632337506836944 * v.HARTREE, places=5)

    def test_xtb_uses_the_charge(self):
        cation = {**INFO, "charge": 1, "multiplicity": 2}
        self.assertGreater(v.xtb_energy(cation, X) - v.xtb_energy(INFO, X), 5)

    def test_openmm_units_and_sign_by_hand(self):
        # E = k/2 (r - r0)^2 with k = 96485 kJ/mol/nm^2 = 10 eV/Å^2, stretched by 0.1 Å:
        # E = 0.05 eV and a force of 1 eV/Å pulls the atoms together.
        energy, forces = h2("0.5*96485.33212*(r-0.08)^2")([[0, 0, 0], [0.9, 0, 0]])
        self.assertAlmostEqual(energy, 0.05, places=8)
        np.testing.assert_allclose(forces, [[1, 0, 0], [-1, 0, 0]], atol=1e-7)


class GradientCheck(unittest.TestCase):
    def setUp(self):
        self.potential = v.openmm_potential(INFO, GAFF)

    def test_reversed_force_fails(self):
        def reversed_force(x):
            energy, forces = self.potential(x)
            return energy, -forces

        self.assertEqual(v.check_gradient(self.potential, [X])["status"], "PASS")
        self.assertEqual(v.check_gradient(reversed_force, [X])["status"], "FAIL")

    def test_error_on_one_atom_is_located(self):
        def faulty(x):
            energy, forces = self.potential(x)
            forces[4, 1] += 0.01
            return energy, forces

        check = v.check_gradient(faulty, [X])
        self.assertEqual((check["status"], check["atom"]), ("FAIL", 4))

    def test_energy_jump_is_inconclusive(self):
        check = v.check_gradient(h2("step(r-0.08)"), [np.array([[0, 0, 0], [0.8, 0, 0]])])
        self.assertEqual(check["status"], "INCONCLUSIVE")


class ScanCheck(unittest.TestCase):
    def check(self, xml, values=SCANS["C-O"][1]):
        return v.check_scan(INFO, v.openmm_potential(INFO, xml), (0, 1), values)

    def test_wrong_equilibrium_fails(self):
        self.assertIn(CO_LENGTH, GAFF)
        wrong = GAFF.replace(CO_LENGTH, CO_LENGTH.replace("0.1423", "0.1473"))
        self.assertEqual(self.check(GAFF)["status"], "PASS")
        check = self.check(wrong)
        self.assertEqual(check["status"], "FAIL")
        self.assertAlmostEqual(check["minimum"]["openmm"], 1.473, places=2)

    def test_minimum_outside_the_scan_is_inconclusive(self):
        self.assertEqual(self.check(GAFF, np.linspace(1.5, 1.6, 5))["status"], "INCONCLUSIVE")

    def test_scan_changes_only_the_chosen_coordinate(self):
        def distance(x, i, j):
            return np.linalg.norm(x[i] - x[j])

        def angle(x):
            a, b = x[0] - x[1], x[5] - x[1]
            return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))

        (stretched,) = v.scan_geometries(INFO, (0, 1), [1.6])
        (bent,) = v.scan_geometries(INFO, (0, 1, 5), [120])
        self.assertAlmostEqual(distance(stretched, 0, 1), 1.6)
        self.assertAlmostEqual(distance(stretched, 1, 5), distance(X, 1, 5))
        self.assertAlmostEqual(angle(stretched), angle(X))
        self.assertAlmostEqual(angle(bent), 120)
        self.assertAlmostEqual(distance(bent, 1, 5), distance(X, 1, 5))
        np.testing.assert_array_equal(bent[:5], X[:5])

    def test_impossible_scans_are_refused(self):
        ring = {"positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "bonds": [[0, 1], [1, 2], [0, 2]]}
        for info, atoms in ((INFO, (0, 5)), (ring, (0, 1))):
            with self.assertRaises(ValueError):
                v.scan_geometries(info, atoms, [1.0])


class PotentialAndRecord(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_generated_xml_uses_gaff_values(self):
        v.make_xml(METHANOL, self.directory / "new.xml")
        self.assertIn(CO_LENGTH, (self.directory / "new.xml").read_text(encoding="utf-8"))

    def test_python_in_xml_is_refused(self):
        path = self.directory / "script.xml"
        for tag in ("Script", "InitializationScript", "Include"):
            path.write_text(f"<ForceField><{tag}>x</{tag}></ForceField>", encoding="utf-8")
            with self.assertRaises(ValueError):
                v.read_xml(path)

    def test_id_and_record(self):
        record = v.validate(METHANOL, "methanol_gaff.xml", SCANS)
        again = v.validate(METHANOL, "methanol_gaff.xml", SCANS)
        morse = v.validate(METHANOL, "methanol_morse.xml", SCANS)
        self.assertRegex(record["id"], r"^CH4O_q0_m1_c3-oh-h1-h1-h1-ho_[0-9a-f]{8}$")
        self.assertEqual(record["id"], again["id"])
        self.assertNotEqual(record["id"], morse["id"])

        path = v.save_record(record, self.directory)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
        with self.assertRaises(FileExistsError):
            v.save_record(record, self.directory)


if __name__ == "__main__":
    unittest.main()
