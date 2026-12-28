# Scientific Validation SDK

`scival` checks energies and forces from atomistic calculations. It answers three questions:

| Scenario | Question | Tool |
|---|---|---|
| Environment migration | Does another machine or platform give the same numbers? | `NumericalComparison` |
| Scientific correctness | Do forces and energy obey the physics they should? | `EnergyForceConsistency`, `TranslationalInvariance` |
| Regression | Did an update change the results? | `NumericalComparison` with a `BaselineStore` |

It is a testing library. It does not manage workflows, choose methods or repair anything.

## Installation

Python 3.10 or later. Only NumPy is required; the backends are optional.

```bash
pip install -e .                      # core and custom Python potentials
pip install -e '.[xtb,openmm,test]'   # everything
```

xTB is used through [tblite](https://tblite.readthedocs.io), the xtb developers' library.

## Usage

```python
from scival import CalculationInput, TestCase, TestRunner
from scival.calculators import XTBCalculator
from scival.validators import EnergyForceConsistency, TranslationalInvariance

water = CalculationInput(
    symbols=("O", "H", "H"),
    positions=[[0.0, 0.0, 0.0], [1.05, 0.02, 0.0], [-0.3, 0.88, 0.1]],  # Å
    method="GFN2-xTB",
    charge=0,
    multiplicity=1,
)
case = TestCase(
    name="water",
    input=water,
    calculator=XTBCalculator(),
    validators=[
        EnergyForceConsistency(force_tolerance=1e-3, step=2e-3, energy_noise=1e-8),
        TranslationalInvariance(energy_tolerance=1e-6, force_tolerance=1e-4),
    ],
)
for result in TestRunner().run([case]):
    print(result.status.value, result.validator, result.message)
```

Each validator gives one `TestResult` with `status`, `message`, `metrics`, `tolerances` and
`details`; `to_json()` and `write_report(results, path)` serialize them.

Results that already exist need no calculator:

```python
TestCase("migration", [comparison], result=new_result, reference=old_result)
```

`CalculationResult.to_dict()` and `from_dict()` move results between machines as JSON.

Regression against a stored baseline:

```python
store = BaselineStore("baselines")
store.save("water", validated_result, validations)      # refuses to overwrite
TestCase(
    "water",
    [NumericalComparison(energy_tolerance=1e-5, force_tolerance=1e-4,
                         allowed_differences=["software_version"])],
    input=water, calculator=XTBCalculator(), reference=lambda: store.load("water"),
)
```

Passing a function as `reference` defers loading to the runner, so a missing file becomes an
ERROR of this case and does not stop the batch.

Examples (all but `regression.py` need both backends):

```bash
python examples/consistency.py    # environment migration
python examples/scientific.py     # physics checks and fault injection V1 to V4
python examples/regression.py     # baselines
python examples/batch.py          # all five statuses in one batch
```

## Statuses

| Status | Meaning |
|---|---|
| PASS | Performed, within tolerance |
| FAIL | Performed, tolerance exceeded |
| ERROR | Invalid or incomparable data, failed calculation, missing dependency |
| SKIP | The method does not apply to this backend |
| INCONCLUSIVE | Numerical evidence too weak to decide |

The runner never retries, switches backends, relaxes tolerances or replaces baselines.

## Validation principles

Internal units are Å, eV and eV/Å. Atom indices start at 0. Tolerances have no defaults, and a
deviation exactly equal to its tolerance passes.

**Comparison.** With `dF_i` the force difference on atom `i`, it reports the absolute total
energy deviation, `|dF_i|` for each atom, the maximum with its atom and element, and the RMSE
`sqrt(sum |dF_i|² / 3N)`. Structure and energy definition must match. Backend, version, method
and parameters must match too, unless named in `allowed_differences`. Agreement does not prove
that either result is correct, and a regression FAIL does not say whether the change is a defect
or an improvement.

**Energy-force consistency.** Forces are compared with central differences of the energy at step
`h`. A second evaluation at `h/2` gives estimates of the truncation error and of slope jumps, and
`energy_noise` covers round-off or SCF noise. The verdict is PASS or FAIL only if it holds for the
whole uncertainty interval, otherwise INCONCLUSIVE. It costs `12N + 1` calculations and applies
to differentiable conservative potentials. `diagnostic_steps` reports other step sizes without
influencing the status.

**Translational invariance.** The system is shifted once and compared with the original. This does
not apply to external position-dependent fields or positional restraints.

These checks find different problems:

| Custom potential | Gradient | Translation | Regression against V1 |
|---|---|---|---|
| V1 correct | PASS | PASS | PASS |
| V2 reversed forces | FAIL | PASS | FAIL |
| V3 spurious position-dependent term | PASS | FAIL | FAIL |
| V4 wrong force constant | PASS | PASS | FAIL |

## Extending

A Python function or callable object needs only the wrapper:

```python
def potential(inp):                       # inp.positions in Å, inp.parameters
    return energy, forces

calculator = CustomCalculator(
    potential, name="my-model", version="1.0",
    energy_definition="potential energy, zero at infinite separation",
    capabilities=Capabilities(translation_invariant=False),   # e.g. an external field
)
```

`energy_unit`, `force_unit` and `returns_gradient` handle other conventions.

For a new backend, subclass `Calculator`, set `name` and `capabilities`, and implement
`calculate(inp)`. Convert to canonical units, return forces rather than gradients, embed the
unmodified `inp`, raise on failure, and import the package inside the method.
`calculators/openmm.py` is a compact model.

For a new check, subclass `Validator` and implement `validate`. Raise `NotApplicableError` in
`precheck` when the method does not apply. No existing module has to change in either case.

## Limitations and assumptions

- Capabilities are declared by the calculator, not detected. A wrong declaration gives a
  misleading SKIP or FAIL.
- Translational invariance is tested for one vector. Rotation and permutation are not tested.
- The uncertainty of the numerical gradient is an estimate. A discontinuity outside the sampled
  points stays undetected.
- The xTB adapter covers GFN1-xTB and GFN2-xTB for molecules, without periodicity or solvation.
  tblite reports no iteration count; an unconverged SCF is an ERROR.
- The OpenMM adapter covers Lennard-Jones clusters of one element without cutoff.
- Cell, periodicity and bonds are part of the data contract and are compared, but both bundled
  third-party adapters reject them.
- A missing optional dependency is an ERROR, not a SKIP, since the requested check did not run.
- Tested on macOS arm64 only.

## Tests

```bash
pytest               # everything; backend tests are skipped if the backend is missing
pytest tests/unit    # needs only NumPy and pytest
```

The recorded run is in [reports/test_report.md](reports/test_report.md), the design in
[docs/architecture.md](docs/architecture.md), and the review of every requirement in
[docs/requirements_review.md](docs/requirements_review.md).
