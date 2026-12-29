"""Potentials: where energies and forces come from.

``load_potential`` accepts

- a JSON file: OpenMM formulas with parameters by atom type, and rules that the formulas must obey
- an XML file: an OpenMM force field
- ``"xtb"``: GFN2-xTB
- a Python function ``f(info, positions) -> (energy, forces)``

Every potential becomes a function ``positions -> (energy, forces)`` in Å, eV and eV/Å. JSON and
XML files use OpenMM units: nm, kJ/mol, radians.
"""

import copy
import inspect
import io
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openmm
import veloxchem as vlx
from openmm import app
from xtb.interface import Calculator as XTBCalculator
from xtb.libxtb import VERBOSITY_MUTED
from xtb.utils import get_method

HARTREE = 27.211386245988  # eV
BOHR = 0.529177210903  # Å
KJ_MOL = 1 / 96.48533212331  # eV


class OutputStream(vlx.OutputStream):
    """VeloxChem's output stream with an additional error printer."""

    def print_error(self, line):
        """Print an error line in the style of ``print_warning``."""
        if self.state:
            self.buffer_lines += ["*" * 11, "*  Error  * " + line, "*" * 11]


def potential_name(source):
    """File name without extension, function name, or ``GFN2-xTB``."""
    if isinstance(source, str) and source == "xtb":
        return "GFN2-xTB"
    if callable(source):
        return getattr(source, "__name__", type(source).__name__)
    return Path(source).stem


def load_potential(source, info, platform_name="Reference", ostream=None):
    """Prepare a potential for the molecule described by ``info``.

    Returns ``evaluate`` (the function), ``form`` (text that defines the
    potential), ``code`` (source of a Python potential) and ``form_check`` (JSON only, else None).
    """
    ostream = ostream or OutputStream(sys.stdout)
    code, form_check = "", None
    if source == "xtb":
        form = "GFN2-xTB"

        def evaluate(positions):
            return xtb_potential(info, positions)

    elif callable(source):
        form = f"python:{potential_name(source)}"

        def evaluate(positions):
            return source(copy.deepcopy(info), positions)  # the function may change its input

        try:
            # An object with __call__ has no source of its own, but its class has.
            code = inspect.getsource(source if hasattr(source, "__name__") else type(source))
        except (OSError, TypeError):
            ostream.print_warning(f"source code of {form} is not available")
    elif Path(source).suffix.lower() == ".json":
        terms = read_json(source)
        form = json.dumps(terms, sort_keys=True)  # layout of the file does not matter
        form_check = check_form(terms)
        evaluate = openmm_potential(json_system(info, terms, ostream), platform_name)
    else:
        form = read_xml(source)
        evaluate = openmm_potential(xml_system(info, form), platform_name)
    return {
        "evaluate": checked(evaluate, info["elements"]),
        "form": form,
        "code": code,
        "form_check": form_check,
    }


# --- calculations ----------------------------------------------------------------------


def xtb_potential(info, positions):
    """GFN2-xTB energy and forces; raises if the SCF fails."""
    # VeloxChem's XtbDriver ignores charge and multiplicity, so xtb is called directly.
    calculator = XTBCalculator(
        get_method("GFN2-xTB"),
        np.array([app.Element.getBySymbol(e).atomic_number for e in info["elements"]]),
        np.asarray(positions) / BOHR,
        charge=info["charge"],
        uhf=info["multiplicity"] - 1,
    )
    calculator.set_verbosity(VERBOSITY_MUTED)
    result = calculator.singlepoint()
    return result.get_energy() * HARTREE, -result.get_gradient() * HARTREE / BOHR


def xml_system(info, xml_text):
    """OpenMM system of the molecule for the potential in the XML."""
    topology = app.Topology()
    residue = topology.addResidue("MOL", topology.addChain())
    atoms = [
        topology.addAtom(f"{e}{i}", app.Element.getBySymbol(e), residue)
        for i, e in enumerate(info["elements"])
    ]
    for i, j in info["bonds"]:
        topology.addBond(atoms[i], atoms[j])
    return app.ForceField(io.StringIO(xml_text)).createSystem(
        topology, nonbondedMethod=app.NoCutoff, rigidWater=False, removeCMMotion=False
    )


def openmm_potential(system, platform_name="Reference"):
    """Return a function ``positions -> (energy, forces)`` for an OpenMM system."""
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName(platform_name),
    )

    def evaluate(positions):
        context.setPositions(np.asarray(positions) / 10)  # nm
        state = context.getState(getEnergy=True, getForces=True)
        forces = np.array(state.getForces()._value) * KJ_MOL / 10
        return state.getPotentialEnergy()._value * KJ_MOL, forces

    return evaluate


def checked(potential, elements):
    """Wrap a potential so that unusable output raises instead of being judged."""

    def evaluate(positions):
        energy, forces = potential(positions.copy())
        energy, forces = float(energy), np.array(forces, dtype=float)
        if forces.shape != (len(elements), 3):
            raise ValueError(f"forces have shape {forces.shape}, expected ({len(elements)}, 3)")
        bad = np.flatnonzero(~np.isfinite(forces).all(axis=1))
        if bad.size:
            atoms = ", ".join(f"{i} ({elements[i]})" for i in bad)
            raise ValueError(f"NaN or infinite forces on atoms {atoms}")
        if not np.isfinite(energy):
            raise ValueError(f"the energy is {energy}")
        return energy, forces

    return evaluate


# --- JSON potential ---------------------------------------------------------------------------

VARIABLES = {"bond": "r", "angle": "theta", "torsion": "theta", "nonbonded": "r"}
"""Kinds of terms and the variable of their formulas."""


def read_json(path):
    """Read the terms of a JSON potential and check their structure."""

    def no_duplicates(pairs):
        names = [name for name, _ in pairs]
        repeated = {name for name in names if names.count(name) > 1}
        if repeated:
            raise ValueError(f"{path}: {sorted(repeated)} given twice")
        return dict(pairs)

    text = Path(path).read_text(encoding="utf-8")
    terms = json.loads(text, object_pairs_hook=no_duplicates)
    if not isinstance(terms, list) or not terms:
        raise ValueError(f"{path}: expected a list of terms")
    for n, term in enumerate(terms):
        where = f"{path}, term {n}"
        unknown = term.keys() - {"kind", "form", "parameters", "rules", "scale14"}
        missing = {"kind", "form", "parameters"} - term.keys()
        if unknown or missing:
            raise ValueError(f"{where}: unknown {sorted(unknown)}, missing {sorted(missing)}")
        if term["kind"] not in VARIABLES:
            raise ValueError(f"{where}: kind must be one of {list(VARIABLES)}")
        if "scale14" in term and term["kind"] != "nonbonded":
            raise ValueError(f"{where}: scale14 belongs to nonbonded terms")
        names = {frozenset(values) for values in term["parameters"].values()}
        if len(names) != 1:
            raise ValueError(f"{where}: all atom types need the same parameter names")
        reserved = next(iter(names)) & {"x", "y", "z", "r", "theta", "scale"}
        if reserved:
            raise ValueError(f"{where}: {sorted(reserved)} cannot be parameter names")
        for rule in term.get("rules", []):
            if "at" not in rule or not rule.keys() <= {"at", "energy", "slope", "curvature"}:
                raise ValueError(f"{where}: a rule has 'at' and energy, slope or curvature")
            if len(rule) < 2:
                raise ValueError(f"{where}: the rule at {rule['at']} checks nothing")
    return terms


def evaluate_formula(formula, values, variable=None, x=0.0):
    """Value and slope of an OpenMM formula at ``variable = x``."""
    # A particle on the x axis in an external field lets OpenMM's own parser do the work.
    force = openmm.CustomExternalForce(f"{formula}; {variable}=x" if variable else str(formula))
    for name, value in values.items():
        force.addGlobalParameter(name, value)
    force.addParticle(0)
    system = openmm.System()
    system.addParticle(1.0)
    system.addForce(force)
    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    context.setPositions([[x, 0, 0]])
    state = context.getState(getEnergy=True, getForces=True)
    return state.getPotentialEnergy()._value, -state.getForces()[0][0]._value


def check_form(terms, tolerance=1e-6):
    """Check the rules that the JSON file states for its own formulas.

    A rule such as ``{"at": "r0", "energy": "0", "slope": "0", "curvature": "k"}`` is tested for
    every atom type. All entries are OpenMM formulas of the parameters. The tolerance is relative
    for values above 1 and absolute below.
    """
    count, failed = 0, []
    for term in terms:
        variable = VARIABLES[term["kind"]]
        for types, values in term["parameters"].items():
            if term["kind"] == "nonbonded":  # two equal atoms
                values = {f"{name}{i}": v for name, v in values.items() for i in (1, 2)} | values
            for rule in term.get("rules", []):
                x = evaluate_formula(rule["at"], values)[0]
                h = 1e-5
                low, middle, high = (
                    evaluate_formula(term["form"], values, variable, p) for p in (x - h, x, x + h)
                )
                found = {
                    "energy": middle[0],
                    "slope": middle[1],
                    "curvature": (high[1] - low[1]) / (2 * h),
                }
                for name in rule.keys() - {"at"}:
                    count += 1
                    expected = evaluate_formula(rule[name], values)[0]
                    # Written so that NaN fails.
                    if not abs(found[name] - expected) <= tolerance * max(1, abs(expected)):
                        failed.append(
                            f"{term['kind']} {types}: {name} at {variable} = {rule['at']} is "
                            f"{found[name]:.6g}, expected {expected:.6g}"
                        )
    if not count:
        return None
    return {"status": "FAIL" if failed else "PASS", "rules": count, "failed": sorted(failed)}


def json_system(info, terms, ostream):
    """OpenMM system for the terms. Every bond and angle must be covered exactly once."""
    types, atoms = info["atom_types"], range(len(info["elements"]))
    neighbours = {i: {b for bond in info["bonds"] for b in bond if i in bond} - {i} for i in atoms}
    bonds = [tuple(bond) for bond in info["bonds"]]
    angles = [(i, j, k) for j in atoms for i in neighbours[j] for k in neighbours[j] if i < k]
    torsions = [
        (i, j, k, l)
        for j, k in bonds
        for i in neighbours[j] - {k}
        for l in neighbours[k] - {j}
        if i != l
    ]
    near = {tuple(sorted(pair)) for pair in bonds} | {(i, k) for i, _, k in angles}
    third = {tuple(sorted((t[0], t[3]))) for t in torsions} - near
    members = {
        "bond": bonds,
        "angle": angles,
        "torsion": torsions,
        "nonbonded": [(i, j) for i in atoms for j in atoms if i < j and (i, j) not in near],
    }
    create = {
        "bond": (openmm.CustomBondForce, "addBond", "addPerBondParameter"),
        "angle": (openmm.CustomAngleForce, "addAngle", "addPerAngleParameter"),
        "torsion": (openmm.CustomTorsionForce, "addTorsion", "addPerTorsionParameter"),
        "nonbonded": (openmm.CustomBondForce, "addBond", "addPerBondParameter"),
    }

    system = openmm.System()
    for _ in atoms:
        system.addParticle(1.0)  # masses do not enter energies and forces
    covered = {kind: [] for kind in VARIABLES}
    for term in terms:
        kind, parameters = term["kind"], term["parameters"]
        make, add, add_parameter = create[kind]
        names = list(next(iter(parameters.values())))
        used = set()
        if kind == "nonbonded":
            main, *definitions = term["form"].split(";")
            force = make(";".join([f"scale*({main})", *definitions]))
            columns = ["scale"] + [f"{name}{i}" for i in (1, 2) for name in names]
        else:
            force, columns = make(term["form"]), names
        for column in columns:
            getattr(force, add_parameter)(column)
        for group in members[kind]:
            if kind == "nonbonded":
                keys = [types[i] for i in group]
                if not all(key in parameters for key in keys):
                    continue
                scale = term.get("scale14", 1.0) if group in third else 1.0
                values = [scale] + [parameters[key][name] for key in keys for name in names]
            else:
                labels = [types[i] for i in group]
                keys = {"-".join(labels), "-".join(reversed(labels))} & parameters.keys()
                if not keys:
                    continue
                if len(keys) > 1:
                    raise ValueError(f"{sorted(keys)} are the same {kind}")
                values = [parameters[key][name] for key in keys for name in names]
            getattr(force, add)(*group, [float(value) for value in values])
            covered[kind].append(group)
            used.update(keys)
        if kind == "nonbonded":  # small molecules may have no pair for a type they contain
            used = set(types)
        unused = sorted(parameters.keys() - used)
        if unused:
            ostream.print_warning(f"{kind} parameters {unused} are not used by this molecule")
        system.addForce(force)

    for kind, groups in members.items():
        repeated = {_name(types, g) for g in covered[kind] if covered[kind].count(g) > 1}
        missing = {_name(types, g) for g in set(groups) - set(covered[kind])}
        if repeated:
            raise ValueError(f"more than one {kind} term for {sorted(repeated)}")
        if missing and kind in ("bond", "angle"):
            raise ValueError(f"no {kind} term for {sorted(missing)}")
        if missing:
            ostream.print_warning(f"no {kind} term for {sorted(missing)}")
    return system


def _name(types, group):
    labels = [types[i] for i in group]
    return "-".join(min(labels, labels[::-1]))


# --- OpenMM XML --------------------------------------------------------------------------------


def make_xml(molecule, path, ostream=None):
    """Write a GAFF starting point: harmonic bonds and angles, torsions, Lennard-Jones.

    Equilibrium values come from GAFF, not from the input geometry (``eq_param=False``).
    Partial charges are zero because no RESP fit is done.
    """
    ostream = ostream or OutputStream(sys.stdout)
    generator = vlx.MMForceFieldGenerator()
    generator.ostream.mute()
    generator.eq_param = False
    generator.create_topology(molecule, resp=False)
    for terms in (generator.bonds, generator.angles, generator.dihedrals, generator.impropers):
        for atoms, term in terms.items():
            if "guessed" in str(term["comment"]).lower():
                ostream.print_warning(
                    f"no GAFF parameters for atoms {atoms}, VeloxChem guessed them"
                )
    ostream.flush()
    with tempfile.TemporaryDirectory() as directory:
        generator.write_openmm_files(str(Path(directory) / "molecule"), "MOL")
        text = (Path(directory) / "molecule.xml").read_text(encoding="utf-8")
    Path(path).write_text(text, encoding="utf-8")


def read_xml(path):
    """Return the XML text. Embedded Python and references to other files are refused."""
    text = Path(path).read_text(encoding="utf-8")
    for tag in ("Script", "InitializationScript", "Include"):
        if ET.fromstring(text).find(f".//{tag}") is not None:
            raise ValueError(f"{path}: <{tag}> is not allowed")
    return text
