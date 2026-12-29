"""Run with ``python -m unittest discover tests``. Uses real xTB and OpenMM calculations."""

import contextlib
import copy
import functools
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ffvalidator import potentials as p
from ffvalidator import validator as v
from ffvalidator.compare import assert_same, compare_records, main, read_h5, write_h5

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
    return p.openmm_potential(p.xml_system(H2_INFO, H2_XML.format(formula)))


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
    return p.OutputStream(None)


class Energies(unittest.TestCase):
    def test_xtb_matches_published_energy(self):
        # SiH4 with GFN2-xTB, from the tblite documentation: -3.7632337506836944 Hartree.
        d = 1.617683897558 * p.BOHR
        silane = {"elements": ["Si", "H", "H", "H", "H"], "charge": 0, "multiplicity": 1}
        x = [[0, 0, 0], [d, d, -d], [-d, -d, -d], [d, -d, d], [-d, d, d]]
        energy, _ = p.xtb_potential(silane, x)
        self.assertAlmostEqual(energy, -3.7632337506836944 * p.HARTREE, places=5)

    def test_xtb_uses_the_charge(self):
        cation = {**INFO, "charge": 1, "multiplicity": 2}
        self.assertGreater(p.xtb_potential(cation, X)[0] - p.xtb_potential(INFO, X)[0], 5)

    def test_openmm_units_and_sign_by_hand(self):
        # E = k/2 (r - r0)^2 with k = 96485 kJ/mol/nm^2 = 10 eV/Å^2, stretched by 0.1 Å:
        # E = 0.05 eV and a force of 1 eV/Å pulls the atoms together.
        energy, forces = h2("0.5*96485.33212*(r-0.08)^2")([[0, 0, 0], [0.9, 0, 0]])
        self.assertAlmostEqual(energy, 0.05, places=8)
        np.testing.assert_allclose(forces, [[1, 0, 0], [-1, 0, 0]], atol=1e-7)


class GradientCheck(unittest.TestCase):
    def setUp(self):
        self.potential = p.openmm_potential(p.xml_system(INFO, GAFF))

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
        over = [i for i, d in enumerate(check["deviation_per_atom"]) if d > check["limit"]]
        self.assertEqual(over, [4])

    def test_status_includes_the_uncertainty(self):
        def cubic(c, error=0.0):
            # At x = 0: D(h) = c*h^2 and dE/dx = 0, so deviation = uncertainty = c*h^2.
            def potential(x):
                forces = np.zeros_like(x)
                forces[0, 0] = -3 * c * x[0, 0] ** 2 + error
                return c * x[0, 0] ** 3, forces

            return v.check_gradient(potential, [np.zeros((2, 3))])

        check = cubic(600)
        self.assertAlmostEqual(check["max_deviation"], 6e-4)
        self.assertAlmostEqual(check["numerical_uncertainty"], 6e-4)
        self.assertEqual(check["status"], "INCONCLUSIVE")  # 6e-4 + 6e-4 > 1e-3
        self.assertEqual(cubic(400)["status"], "PASS")
        self.assertEqual(cubic(13000, error=940)["status"], "FAIL")

    def test_unreliable_atom_does_not_hide_a_wrong_one(self):
        def potential(x):  # a steep but correct term on atom 0, a wrong force on atom 1
            forces = np.zeros_like(x)
            forces[0, 0], forces[1, 0] = -3e6 * x[0, 0] ** 2, 0.5
            return 1e6 * x[0, 0] ** 3, forces

        check = v.check_gradient(potential, [np.zeros((2, 3))])
        self.assertGreater(check["numerical_uncertainty"], 0.5)
        self.assertEqual(check["status"], "FAIL")

    def test_kink_is_inconclusive(self):
        # Central differences average the slopes -5 and 5 to the force 0.
        def kink(x):
            return 5 * abs(x[0, 0]), np.zeros_like(x)

        check = v.check_gradient(kink, [np.zeros((2, 3))])
        self.assertEqual(check["status"], "INCONCLUSIVE")
        self.assertAlmostEqual(check["numerical_uncertainty"], 5)  # half of the slope jump

    def test_energy_jump_is_inconclusive(self):
        check = v.check_gradient(h2("step(r-0.08)"), [np.array([[0, 0, 0], [0.8, 0, 0]])])
        self.assertEqual(check["status"], "INCONCLUSIVE")


class InvarianceCheck(unittest.TestCase):
    @staticmethod
    def with_extra(energy, forces):
        gaff = p.openmm_potential(p.xml_system(INFO, GAFF))

        def potential(info, x):
            e, f = gaff(x)
            return e + energy(x), f + forces(x)

        return potential

    def broken(self, potential, **settings):
        record, _ = compute({"molecule": METHANOL, "potential": potential, **settings})
        # All three errors have consistent forces, which the gradient check accepts.
        self.assertEqual(record["checks"]["gradient"]["status"], "PASS")
        return record["checks"]["invariance"].get("broken"), record["status"]

    def test_dependence_on_position(self):
        trap = self.with_extra(lambda x: 0.025 * (x**2).sum(), lambda x: -0.05 * x)
        self.assertEqual(self.broken(trap), (["translation", "rotation"], "FAIL"))
        self.assertEqual(self.broken(trap, external_field=True), (None, "PASS"))

    def test_constant_pull(self):
        def pull(x):
            return np.tile([0, 0, -0.3], (len(x), 1))

        wrong = self.with_extra(lambda x: 0.3 * x[:, 2].sum(), pull)
        self.assertEqual(self.broken(wrong), (["translation", "rotation"], "FAIL"))

    def test_preferred_direction(self):
        def orient(x):
            forces = np.zeros_like(x)
            forces[0, 2], forces[1, 2] = 0.1, -0.1
            return forces

        wrong = self.with_extra(lambda x: 0.1 * (x[1, 2] - x[0, 2]), orient)
        self.assertEqual(self.broken(wrong), (["rotation"], "FAIL"))


class ScanCheck(unittest.TestCase):
    def check(self, xml, values=SCANS["C-O"][1]):
        return v.check_scan(INFO, p.openmm_potential(p.xml_system(INFO, xml)), (0, 1), values, 0.02)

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


class JsonPotential(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "p.json"
        self.terms = json.loads((EXAMPLES / "methanol_morse.json").read_text(encoding="utf-8"))
        self.morse, self.harmonic, self.angle = self.terms[:3]

    def run_terms(self, text=None):
        self.path.write_text(text or json.dumps(self.terms), encoding="utf-8")
        return compute({"molecule": METHANOL, "potential": self.path})

    def assert_error(self, message, text=None):
        record, _ = self.run_terms(text)
        self.assertEqual(record["status"], "ERROR")
        self.assertRegex(record["error"], message)

    def test_same_as_xml(self):
        x = X + np.random.default_rng(0).normal(0, 0.05, X.shape)
        for name in ("methanol_gaff", "methanol_morse"):
            (e1, f1), (e2, f2) = (
                p.load_potential(EXAMPLES / f"{name}.{kind}", INFO)["evaluate"](x)
                for kind in ("xml", "json")
            )
            self.assertAlmostEqual(e1, e2, places=10)
            np.testing.assert_allclose(f1, f2, atol=1e-10)

    def test_rules_hold(self):
        record, _ = self.run_terms()
        self.assertEqual(record["checks"]["form"], {"status": "PASS", "rules": 20, "failed": []})

    def test_broken_rules_are_named(self):
        # Without the square the curve is no potential well: slope D*a at r0 instead of 0.
        self.morse["form"] = "D*(1-exp(-a*(r-r0)))"
        record, text = self.run_terms()
        self.assertEqual(record["checks"]["form"]["status"], "FAIL")
        self.assertEqual(record["status"], "FAIL")
        self.assertIn("bond c3-oh: slope at r = r0 is 6554.8, expected 0", text)
        # The formula is wrong but consistent, so the gradient check cannot see it.
        self.assertEqual(record["checks"]["gradient"]["status"], "PASS")

    def test_rule_without_a_value_fails(self):
        self.morse["rules"] = [{"at": "r0", "energy": "log(-D)"}]
        record, _ = self.run_terms()
        self.assertEqual(record["checks"]["form"]["status"], "FAIL")

    def test_no_rules_no_form_check(self):
        for term in self.terms:
            term.pop("rules", None)
        record, _ = self.run_terms()
        self.assertEqual(list(record["checks"]), ["gradient", "invariance"])

    def test_layout_does_not_change_the_id_but_a_parameter_does(self):
        first, _ = self.run_terms()
        second, _ = self.run_terms(json.dumps(self.terms, indent=7))
        self.assertEqual(first["hash"], second["hash"])
        self.morse["parameters"]["c3-oh"]["D"] = 351
        self.assertNotEqual(first["hash"], self.run_terms()[0]["hash"])

    def test_reversed_type_order_is_the_same_bond(self):
        first, _ = self.run_terms()
        self.morse["parameters"] = {"oh-c3": self.morse["parameters"]["c3-oh"]}
        self.assertEqual(first["energy"], self.run_terms()[0]["energy"])

    def test_missing_and_repeated_terms(self):
        self.terms.append(copy.deepcopy(self.morse))
        self.assert_error("more than one bond term.*c3-oh")
        self.terms = self.terms[1:-1]
        self.assert_error("no bond term.*c3-oh")

    def test_missing_torsion_and_unused_type_only_warn(self):
        self.terms = [t for t in self.terms if t["kind"] != "torsion"]
        self.harmonic["parameters"]["c3-cl"] = {"k": 1.0, "r0": 0.2}
        record, text = self.run_terms()
        self.assertEqual(record["status"], "PASS")
        self.assertIn("* Warning * no torsion term", text)
        self.assertIn("* Warning * bond parameters ['c3-cl'] are not used", text)

    def test_undefined_parameter(self):
        self.morse["form"] = "D*(r-r00)^2"
        self.assert_error("r00")

    def test_malformed_files(self):
        good = {"kind": "bond", "form": "k*r", "parameters": {"c3-oh": {"k": 1}}}
        for change in (
            {"kind": "bnd"},
            {"color": 1},
            {"scale14": 0.5},
            {"parameters": {}},
            {"parameters": {"c3-oh": {"k": 1}, "c3-h1": {"q": 1}}},
            {"parameters": {"c3-oh": {"r": 1}}},
            {"rules": [{"energy": "0"}]},
            {"rules": [{"at": "1"}]},
            {"rules": [{"at": "1", "enrgy": "0"}]},
        ):
            with self.subTest(change):
                self.assert_error("ValueError", json.dumps([{**good, **change}]))
        self.assert_error("ValueError", "[]")
        self.assert_error("JSONDecodeError", "[{")
        self.assert_error("given twice", '[{"kind": "bond", "kind": "angle"}]')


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
        p.make_xml(METHANOL, self.directory / "new.xml", quiet())
        self.assertIn(CO_LENGTH, (self.directory / "new.xml").read_text(encoding="utf-8"))

    def test_python_in_xml_is_refused(self):
        path = self.directory / "script.xml"
        for tag in ("Script", "InitializationScript", "Include"):
            path.write_text(f"<ForceField><{tag}>x</{tag}></ForceField>", encoding="utf-8")
            with self.assertRaises(ValueError):
                p.read_xml(path)

    def test_h5_round_trip_and_no_overwriting(self):
        record, _ = compute(CASE)
        path = self.directory / "r.h5"
        write_h5(path, record)
        self.assertEqual(read_h5(path, record["id"]), record)
        self.assertEqual(read_h5(path), {record["id"]: record})
        with self.assertRaises(FileExistsError):
            write_h5(path, {**record, "energy": 0.0})
        self.assertEqual(read_h5(path, record["id"])["energy"], record["energy"])
        write_h5(path, {**record, "energy": 0.0}, overwrite=True)
        self.assertEqual(read_h5(path, record["id"])["energy"], 0.0)
        with self.assertRaises(KeyError):
            read_h5(path, "unknown")
        with self.assertRaises(ValueError):
            write_h5(path, {"status": "ERROR"})

    def test_failed_write_leaves_the_file_unchanged(self):
        path = self.directory / "r.h5"
        write_h5(path, {"id": "a", "energy": 1.0})
        path.chmod(0o640)
        before = path.read_bytes()
        bad = [{"id": "a", "energy": 2.0}, {"id": "b", "checks": {"scan C/O": 1}}]
        with self.assertRaises(ValueError):
            write_h5(path, bad, overwrite=True)
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            write_h5(self.directory / "new.h5", bad)
        self.assertEqual(list(self.directory.iterdir()), [path])
        # A successful write replaces the file, but keeps its permissions and links to it.
        link = self.directory / "link.h5"
        link.symlink_to(path)
        write_h5(link, bad[0], overwrite=True)
        self.assertTrue(link.is_symlink())
        self.assertEqual(read_h5(path), {"a": bad[0]})
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(sorted(self.directory.iterdir()), [link, path])

    def test_empty_values_survive_h5(self):
        record = {"id": "a", "none": None, "text": "", "empty": [], "flag": True}
        write_h5(self.directory / "r.h5", record)
        self.assertEqual(read_h5(self.directory / "r.h5", "a"), record)


class Validator(unittest.TestCase):
    def test_id(self):
        first, _ = compute(CASE)
        again, _ = compute({**CASE, "name": "other name"}, platform="CPU")
        morse, _ = compute({**CASE, "potential": EXAMPLES / "methanol_morse.xml"})
        self.assertRegex(first["id"], r"^CH4O_q0_m1_c3-oh-h1-h1-h1-ho_methanol_gaff_[0-9a-f]{8}$")
        self.assertNotEqual(first["id"], morse["id"])
        self.assertEqual(first["hash"], again["hash"])
        self.assertNotEqual(first["hash"], morse["hash"])

    def test_minimal_use(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.h5"
            validator = v.ForceFieldValidator(quiet())
            args = (
                EXAMPLES / "methanol.xyz",
                EXAMPLES / "methanol_morse.json",
                [(0, 1), (0, 1, 5)],
            )
            record = validator.validate(*args)
            self.assertEqual(record["status"], "PASS")
            self.assertEqual(
                list(record["checks"]),
                ["form", "gradient", "invariance", "scan C0-O1", "scan C0-O1-H5"],
            )
            validator.save(path)
            self.assertEqual(validator.load(path), {record["id"]: record})
            validator.validate(*args)
            self.assertEqual(len(validator.records), 1)
            self.assertEqual(validator.compare(path)[record["id"]][0], "PASS")
            # Unknown ids and failed cases must not disappear silently.
            other = validator.validate(METHANOL, "xtb")
            validator.validate("missing.xyz", "xtb")
            self.assertEqual(validator.compare(path)[other["id"]][0], "ERROR")
            validator.make_xml(METHANOL, Path(directory) / "m.xml")
            self.assertEqual(
                validator.validate(METHANOL, Path(directory) / "m.xml")["status"], "PASS"
            )

    def test_compare_reports_crashed_and_missing_cases(self):
        def fine(info, positions):
            return 0.0, np.zeros_like(positions)

        def crash(info, positions):
            raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.h5"
            validator = v.ForceFieldValidator(quiet())
            old = validator.validate(METHANOL, fine)
            validator.save(path)
            crash.__name__ = "fine"  # the new version of the same potential
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                validator = v.ForceFieldValidator()
                validator.validate(METHANOL, crash, name="new version")
                outcome = validator.compare(path)
        self.assertEqual(outcome, {"new version": ("ERROR", "RuntimeError: boom")})
        self.assertRegex(text.getvalue(), rf"\* Warning \* .*{old['id']}")

    def test_rewritten_formula_finds_its_baseline(self):
        terms = json.loads((EXAMPLES / "methanol_gaff.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path, baseline = Path(directory) / "mine.json", Path(directory) / "b.h5"

            def validate(form, k=1.0):
                changed = copy.deepcopy(terms)
                changed[0]["form"] = form
                changed[0].pop("rules")
                changed[0]["parameters"]["c3-oh"]["k"] *= k
                path.write_text(json.dumps(changed), encoding="utf-8")
                validator = v.ForceFieldValidator(quiet())
                validator.force_limit = 2e-3 if k != 1 else 1e-3  # a setting of the check only
                return validator, validator.validate(METHANOL, path)

            validator, first = validate("k/2*(r-r0)^2")
            validator.save(baseline)
            validator, second = validate("0.5*k*(r-r0)*(r-r0)")
            self.assertNotEqual(first["hash"], second["hash"])
            self.assertEqual(validator.compare(baseline)[first["id"]][0], "PASS")
            self.assertEqual(validator.compare(baseline, migration=True)[first["id"]][0], "ERROR")
            validator, _ = validate("k/2*(r-r0)^2", k=1.1)
            self.assertEqual(validator.compare(baseline)[first["id"]][0], "FAIL")

    def test_only_passed_records_become_a_baseline(self):
        def wrong(info, positions):
            return 0.0, np.ones_like(positions)

        validator = v.ForceFieldValidator(quiet())
        validator.validate(METHANOL, "xtb")
        validator.validate(METHANOL, wrong)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "b.h5"
            with self.assertRaisesRegex(ValueError, r"wrong \(FAIL\)"):
                validator.save(path)
            self.assertFalse(path.exists())
            validator.save(path, allow_failed=True)
            self.assertEqual(len(validator.load(path)), 2)

    def test_replacing_other_input_warns(self):
        validator_cases = [CASE, {**CASE, "scans": None}]
        _, text = compute(validator_cases)
        self.assertIn("* Warning * replaces a record", text)

    def test_lambda_is_refused(self):
        record, _ = compute(
            {"molecule": METHANOL, "potential": lambda info, x: (0.0, np.zeros_like(x))}
        )
        self.assertEqual(record["status"], "ERROR")
        self.assertIn("use a function with a name", record["error"])

    def test_partial_is_refused_unless_named(self):
        def scaled(info, positions, energy):
            return energy, np.zeros_like(positions)

        potential = functools.partial(scaled, energy=1.0)
        record, _ = compute({"molecule": METHANOL, "potential": potential})
        self.assertEqual(record["status"], "ERROR")
        self.assertIn("use a function with a name", record["error"])
        potential.__name__ = "scaled_1"
        record, _ = compute({"molecule": METHANOL, "potential": potential})
        self.assertEqual((record["status"], record["potential_name"]), ("PASS", "scaled_1"))

    def test_callable_object_stores_the_code_of_its_class(self):
        class Model:
            def __call__(self, info, positions):
                return 0.0, np.zeros_like(positions)

        record, text = compute({"molecule": METHANOL, "potential": Model()})
        self.assertEqual((record["status"], record["potential_name"]), ("PASS", "Model"))
        self.assertIn("class Model:", record["potential_code"])
        self.assertNotIn("is not available", text)

    def test_replacing_other_code_warns(self):
        def first():
            def same(info, positions):
                return 0.0, np.zeros_like(positions)

            return same

        def second():
            def same(info, positions):
                return 1.0, np.zeros_like(positions)

            return same

        cases = [{"molecule": METHANOL, "potential": f} for f in (first(), first(), second())]
        _, text = compute(cases[:2])
        self.assertNotIn("replaces a record", text)
        (old, _, new), text = compute(cases)
        self.assertEqual((old["id"], old["hash"]), (new["id"], new["hash"]))
        self.assertIn("* Warning * replaces a record", text)

    def test_potential_cannot_change_the_input(self):
        seen = []

        def careless(info, positions):
            seen.append(info["positions"][0][0])
            info["positions"][0][0] += 1.0
            info["elements"].reverse()
            return 0.0, np.zeros_like(positions)

        record, _ = compute({"molecule": METHANOL, "potential": careless})
        self.assertEqual(record["input"]["molecule"], INFO)
        self.assertEqual(record["id"], v.make_id(INFO, "careless"))
        self.assertEqual(set(seen), {INFO["positions"][0][0]})

    def test_each_failed_case_is_kept(self):
        validator = v.ForceFieldValidator(quiet())
        for name in ("a.xyz", "b.xyz", "b.xyz"):
            validator.validate(name, "xtb")
        self.assertEqual(
            [r["name"] for r in validator.records], ["a.xyz, GFN2-xTB", "b.xyz, GFN2-xTB"]
        )

    def test_default_scan_range(self):
        np.testing.assert_allclose(v.default_scan(INFO, (0, 1))[[0, 5, 10]], [1.25, 1.40, 1.55])
        np.testing.assert_allclose(v.default_scan(INFO, (0, 1, 5))[[0, 5, 10]], [91, 106, 121])
        record, _ = compute({**CASE, "scans": [(0, 1, 5, 2)]})
        self.assertEqual(record["status"], "ERROR")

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

    def test_all_wrong_atoms_are_listed(self):
        def faulty(info, positions):
            forces = np.zeros_like(positions)
            forces[1, 0], forces[4, 2] = 0.02, 0.05
            return 0.0, forces

        _, text = compute({"molecule": METHANOL, "potential": faulty})
        self.assertIn("2 atoms over the limit 0.001: 4 (H) 5.0e-02, 1 (O) 2.0e-02 eV/Å", text)

    def test_atoms_without_a_finite_force_are_named(self):
        def faulty(info, positions):
            forces = np.zeros_like(positions)
            forces[0, 0], forces[1, 2] = np.nan, np.inf
            return 0.0, forces

        record, _ = compute({"molecule": METHANOL, "potential": faulty})
        self.assertIn("forces on atoms 0 (C), 1 (O)", record["error"])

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
        two = self.changed(atom=1, force=0.01)
        two["forces"][5][0] -= 0.02
        with self.assertRaisesRegex(
            AssertionError, r"2 atoms .*: 5 \(H\) 2.0e-02, 1 \(O\) 1.0e-02"
        ):
            assert_same(self.record, two)

    def test_nan_is_an_error(self):
        i = self.record["id"]
        for change in ({"energy": np.nan}, {"force": np.nan}, {"energy": np.inf}):
            bad = self.changed(**change)
            for reference, record in ((self.record, bad), (bad, self.record), (bad, bad)):
                with self.subTest(change):
                    with self.assertRaises(ValueError):
                        assert_same(reference, record)
                    outcome = compare_records({i: reference}, {i: record}, ostream=quiet())
                    self.assertEqual(outcome[i][0], "ERROR")

    def test_different_input_is_not_comparable(self):
        other, _ = compute({"molecule": ACETATE, "potential": "xtb"})
        with self.assertRaises(ValueError):
            assert_same(self.record, other)

    def test_files(self):
        other, _ = compute({"molecule": ACETATE, "potential": "xtb"})
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory) / "old.h5", Path(directory) / "new.h5"
            write_h5(old, [self.record, other])
            write_h5(new, self.changed(energy=1))
            outcome = compare_records(read_h5(old), read_h5(new), ostream=quiet())
        self.assertEqual(outcome[self.record["id"]][0], "FAIL")
        self.assertEqual(outcome[other["id"]][0], "ERROR")

    def test_command_line_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            empty, full = f"{directory}/empty.h5", f"{directory}/full.h5"
            write_h5(empty, [])
            write_h5(full, self.record)
            for old, new, failed in (
                (full, full, False),
                (empty, empty, True),
                (empty, full, True),
                (full, empty, True),
            ):
                command = ["ffvalidator-compare", old, new]
                with self.subTest(command[1:]), mock.patch.object(sys, "argv", command):
                    with contextlib.redirect_stdout(io.StringIO()):
                        with contextlib.redirect_stderr(io.StringIO()):
                            with self.assertRaises(SystemExit) as stop:
                                main()
                    self.assertEqual(bool(stop.exception.code), failed)

    def test_migration_needs_the_same_versions(self):
        i = self.record["id"]

        def outcome(change, migration):
            other = copy.deepcopy(self.record)
            other["versions"].update(change)
            return compare_records(
                {i: self.record}, {i: other}, migration=migration, ostream=quiet()
            )[i][0]

        self.assertEqual(outcome({"openmm": "7.0"}, False), "PASS")
        self.assertEqual(outcome({"openmm": "7.0"}, True), "ERROR")
        self.assertEqual(outcome({"system": "Linux x86_64"}, True), "PASS")

    def test_stored_baseline_is_reproduced(self):
        baseline = read_h5(EXAMPLES / "baseline.h5", self.record["id"])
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
