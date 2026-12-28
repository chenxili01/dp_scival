"""Run with ``python -m unittest discover tests``. Uses real xTB and OpenMM calculations."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import validator as v
from compare import assert_same, compare_files

EXAMPLES = Path(__file__).parents[1] / "examples"
METHANOL = v.read_molecule(EXAMPLES / "methanol.xyz")
ACETATE = v.read_molecule(EXAMPLES / "acetate.xyz")
INFO = v.describe(METHANOL)
X = np.array(INFO["positions"])
GAFF = (EXAMPLES / "methanol_gaff.xml").read_text(encoding="utf-8")
CO_LENGTH = 'class2="2_MOL" length="0.1423"'
SCANS = {"C-O": ((0, 1), np.linspace(1.30, 1.55, 11))}
CASE = {
    "molecule": EXAMPLES / "methanol.xyz",
    "potential": EXAMPLES / "methanol_gaff.xml",
    "scans": SCANS,
}

H2_INFO = {"elements": ["H", "H"], "bonds": [[0, 1]]}
H2_XML = """<ForceField>
<AtomTypes><Type name="h" class="h" element="H" mass="1"/></AtomTypes>
<Residues><Residue name="H2"><Atom name="A" type="h"/><Atom name="B" type="h"/>
<Bond atomName1="A" atomName2="B"/></Residue></Residues>
<CustomBondForce energy="{}"><Bond class1="h" class2="h"/></CustomBondForce></ForceField>"""


def h2(formula):
    return v.openmm_potential(H2_INFO, H2_XML.format(formula))


def compute(cases, **settings):
    """Return the result and the printed text."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        validator = v.ForceFieldValidator()
        for name, value in settings.items():
            setattr(validator, name, value)
        result = validator.compute(cases)
    return result, text.getvalue()


def quiet():
    return v.OutputStream(None)


class Energies(unittest.TestCase):
    def test_xtb_matches_published_energy(self):
        # SiH4 with GFN2-xTB, from the tblite documentation: -3.7632337506836944 Hartree.
        d = 1.617683897558 * v.BOHR
        silane = {"elements": ["Si", "H", "H", "H", "H"], "charge": 0, "multiplicity": 1}
        x = [[0, 0, 0], [d, d, -d], [-d, -d, -d], [d, -d, d], [-d, d, d]]
        energy, _ = v.xtb_potential(silane, x)
        self.assertAlmostEqual(energy, -3.7632337506836944 * v.HARTREE, places=5)

    def test_xtb_uses_the_charge(self):
        cation = {**INFO, "charge": 1, "multiplicity": 2}
        self.assertGreater(v.xtb_potential(cation, X)[0] - v.xtb_potential(INFO, X)[0], 5)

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
        return v.check_scan(INFO, v.openmm_potential(INFO, xml), (0, 1), values, 0.02)

    def test_wrong_equilibrium_fails(self):
        self.assertIn(CO_LENGTH, GAFF)
        wrong = GAFF.replace(CO_LENGTH, CO_LENGTH.replace("0.1423", "0.1473"))
        self.assertEqual(self.check(GAFF)["status"], "PASS")
        check = self.check(wrong)
        self.assertEqual(check["status"], "FAIL")
        self.assertAlmostEqual(check["minimum"]["potential"], 1.473, places=2)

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


class Files(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_charge_and_multiplicity_from_xyz(self):
        self.assertEqual((ACETATE.get_charge(), ACETATE.get_multiplicity()), (-1, 1))
        lines = (EXAMPLES / "methanol.xyz").read_text(encoding="utf-8").splitlines()
        path = self.directory / "m.xyz"

        def read(comment):
            path.write_text("\n".join([lines[0], comment, *lines[2:]]) + "\n", encoding="utf-8")
            return v.read_molecule(path)

        cation = read("charge=+1 multiplicity=2")
        self.assertEqual((cation.get_charge(), cation.get_multiplicity()), (1, 2))
        with self.assertRaises(ValueError):
            read("charge=1 multiplicity=1")
        path.write_text("\n".join([lines[0], "", *lines[2:]]) + "\n", encoding="utf-8")
        _, text = compute({"molecule": path, "potential": "xtb"})
        self.assertIn("* Warning * ", text)

    def test_generated_xml_uses_gaff_values(self):
        v.make_xml(METHANOL, self.directory / "new.xml", quiet())
        self.assertIn(CO_LENGTH, (self.directory / "new.xml").read_text(encoding="utf-8"))

    def test_python_in_xml_is_refused(self):
        path = self.directory / "script.xml"
        for tag in ("Script", "InitializationScript", "Include"):
            path.write_text(f"<ForceField><{tag}>x</{tag}></ForceField>", encoding="utf-8")
            with self.assertRaises(ValueError):
                v.read_xml(path)

    def test_h5_round_trip_and_no_overwriting(self):
        record, _ = compute(CASE)
        path = self.directory / "r.h5"
        v.write_h5(path, record)
        self.assertEqual(v.read_h5(path, record["id"]), record)
        self.assertEqual(v.read_h5(path), {record["id"]: record})
        with self.assertRaises(FileExistsError):
            v.write_h5(path, {**record, "energy": 0.0})
        self.assertEqual(v.read_h5(path, record["id"])["energy"], record["energy"])
        v.write_h5(path, {**record, "energy": 0.0}, overwrite=True)
        self.assertEqual(v.read_h5(path, record["id"])["energy"], 0.0)
        with self.assertRaises(KeyError):
            v.read_h5(path, "unknown")
        with self.assertRaises(ValueError):
            v.write_h5(path, {"status": "ERROR"})

    def test_empty_values_survive_h5(self):
        record = {"id": "a", "none": None, "text": "", "empty": [], "flag": True}
        v.write_h5(self.directory / "r.h5", record)
        self.assertEqual(v.read_h5(self.directory / "r.h5", "a"), record)


class Validator(unittest.TestCase):
    def test_id(self):
        first, _ = compute(CASE)
        again, _ = compute({**CASE, "name": "other name"}, platform="CPU")
        morse, _ = compute({**CASE, "potential": EXAMPLES / "methanol_morse.xml"})
        self.assertRegex(first["id"], r"^CH4O_q0_m1_c3-oh-h1-h1-h1-ho_[0-9a-f]{8}$")
        self.assertEqual(first["hash"], again["hash"])
        self.assertNotEqual(first["hash"], morse["hash"])

    def test_batch_continues_after_errors(self):
        def crash(info, positions):
            raise RuntimeError("boom")

        def wrong_shape(info, positions):
            return 0.0, np.zeros(3)

        def not_finite(info, positions):
            return float("nan"), np.zeros_like(positions)

        def wrong_force(info, positions):
            return 0.0, np.ones_like(positions)

        methanol = {"molecule": METHANOL}
        records, text = compute(
            [
                {**methanol, "potential": crash},
                {**methanol, "potential": wrong_shape},
                {**methanol, "potential": not_finite},
                {"molecule": "missing.xyz", "potential": "xtb"},
                {**methanol, "potential": "missing.xml"},
                {**CASE, "potential": "xtb"},
                {"potential": "xtb"},
                {**methanol, "potential": "xtb", "scan": {}},
                {**methanol, "potential": wrong_force},
                {"molecule": ACETATE, "potential": "xtb"},
            ]
        )
        self.assertEqual([r["status"] for r in records], ["ERROR"] * 8 + ["FAIL", "PASS"])
        self.assertIn("boom", records[0]["error"])
        self.assertEqual(text.count("*  Error  * "), 8)

    def test_inconclusive_prints_a_warning(self):
        record, text = compute({**CASE, "scans": {"C-O": ((0, 1), np.linspace(1.5, 1.6, 5))}})
        self.assertEqual(record["status"], "INCONCLUSIVE")
        self.assertIn("* Warning * scan C-O", text)


class Compare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, _ = compute({"molecule": METHANOL, "potential": "xtb"})

    def changed(self, energy=0.0, atom=0, force=0.0):
        record = copy.deepcopy(self.record)
        record["energy"] += energy
        record["forces"][atom][1] += force
        return record

    def test_limits_and_worst_atom(self):
        assert_same(self.record, self.record)
        same = assert_same(self.record, self.changed(5e-5, 5, 5e-4))
        self.assertEqual((same["atom"], same["element"]), (5, "H"))
        self.assertAlmostEqual(same["max_force"], 5e-4)
        with self.assertRaisesRegex(AssertionError, "energy differs by 2"):
            assert_same(self.record, self.changed(energy=2e-4))
        with self.assertRaisesRegex(AssertionError, r"atom 1 \(O\)"):
            assert_same(self.record, self.changed(atom=1, force=0.01))

    def test_different_input_is_not_comparable(self):
        other, _ = compute({"molecule": ACETATE, "potential": "xtb"})
        with self.assertRaises(ValueError):
            assert_same(self.record, other)

    def test_files(self):
        other, _ = compute({"molecule": ACETATE, "potential": "xtb"})
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory) / "old.h5", Path(directory) / "new.h5"
            v.write_h5(old, [self.record, other])
            v.write_h5(new, self.changed(energy=1))
            outcome = compare_files(old, new, ostream=quiet())
        self.assertEqual(outcome[self.record["id"]][0], "FAIL")
        self.assertEqual(outcome[other["id"]][0], "ERROR")

    def test_stored_baseline_is_reproduced(self):
        baseline = v.read_h5(EXAMPLES / "baseline.h5", self.record["id"])
        assert_same(baseline, self.record)

    def test_changed_python_potential_keeps_its_id(self):
        def make(k):
            def spring(info, positions):
                d = positions[1] - positions[0]
                forces = np.zeros_like(positions)
                forces[0], forces[1] = k * d, -k * d
                return k / 2 * d @ d, forces

            return {"molecule": METHANOL, "potential": spring}

        (old, new), _ = compute([make(1.0), make(1.1)])
        self.assertEqual((old["status"], new["status"]), ("PASS", "PASS"))
        with self.assertRaises(AssertionError):
            assert_same(old, new)


if __name__ == "__main__":
    unittest.main()
