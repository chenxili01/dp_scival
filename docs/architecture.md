# Architecture and implementation plan

## Scope

A Python SDK that checks energies and forces from atomistic calculations in three
scenarios: environment migration, scientific correctness, and regression. It does not
manage workflows, choose methods, or repair anything.

## Components

| Component | Module | Responsibility |
|---|---|---|
| `CalculationInput`, `CalculationResult` | `core/models.py` | Data contracts, JSON round trip |
| `Calculator`, `Capabilities` | `core/interfaces.py` | Backend interface and declared properties |
| `Validator` | `core/interfaces.py` | `precheck` (before calculation) and `validate` (after) |
| `Status`, `TestResult` | `core/results.py` | Structured outcome |
| `check_result`, `check_comparable`, `evaluate` | `core/checks.py` | Result validity and comparability |
| unit conversion | `core/units.py` | Explicit conversion factors |
| `XTBCalculator`, `OpenMMCalculator`, `CustomCalculator` | `calculators/` | Adapters |
| `NumericalComparison`, `EnergyForceConsistency`, `TranslationalInvariance` | `validators/` | Algorithms |
| `BaselineStore` | `baseline.py` | Save and load reference results |
| `TestCase`, `TestRunner` | `runner.py` | Sequential execution, exception isolation |

Validators see only the `Calculator` interface. Adapters never import validators.

## Data flow

    TestCase(input, calculator, validators, reference)
      -> precheck of each validator        SKIP / ERROR possible, no calculation yet
      -> calculator.calculate(input)       once per case; omitted if a result is supplied
      -> check_result                      units, shape, finiteness, metadata, convergence
      -> validator.validate(result, ...)   PASS / FAIL / INCONCLUSIVE, may calculate more
      -> list[TestResult]                  one per validator

`input`, `result` and `reference` may be zero-argument callables. They are resolved inside
the runner, so a missing baseline file is isolated like any other failure.

## Data contracts

Canonical units are Å, eV and eV/Å. Adapters convert and turn gradients into forces.
`CalculationInput` validates itself on construction and holds read-only arrays.
`CalculationResult` may hold bad data (NaN, wrong shape), so stored files can be loaded
and diagnosed; `check_result` decides whether it is usable. A result also carries an
`energy_definition` string, because energies with different zeros must not be compared.

Charge and multiplicity may be `None` ("not applicable"). A backend that needs them
rejects `None` instead of assuming a value.

## Scientific decisions

**Comparison.** With `dF_i = F_i(candidate) - F_i(reference)`:

- energy deviation `|dE|`, total energy, eV
- atomic force deviation `|dF_i|` (Euclidean norm), eV/Å; atom indices start at 0
- force RMSE `sqrt(sum_i |dF_i|^2 / (3N))`, over Cartesian components
- a deviation equal to the tolerance passes; the test is `<=` on float64 with no slack

**Comparability.** Structure, charge, spin, cell, topology and energy definition must
always match. Backend, version, method and parameters must match unless the caller names
them in `allowed_differences`. Migration tests allow nothing; regression tests usually
allow `software_version`. Incomparable results are an ERROR, never a FAIL.

**Energy-force consistency.** Central differences `D(h) = [E(x+h)-E(x-h)]/2h`, at `h` and
`h/2`. The uncertainty `u` of `D(h)` is the sum of three estimates, taken as the largest
over atoms:

- truncation, `4/3 |D(h) - D(h/2)|` (leading error is O(h²))
- energy noise, `noise / h`
- slope discontinuity, from the part of `E(x+h)+E(x-h)-2E(x)` that scales as `h`, not `h²`

With `r` the largest `|F_i + D_i|`: PASS if `r + u <= tol`, FAIL if `r - u > tol`,
otherwise INCONCLUSIVE. A large uncertainty therefore cannot give either verdict by
accident. An optional step scan is reported but never affects the status.

It applies to differentiable, conservative potentials whose forces were not themselves
obtained by finite differences; otherwise SKIP.

**Translational invariance.** Shift all atoms by one vector and reuse the comparison
metrics. It applies when the calculator declares that its model should be invariant.
External fields and positional restraints should declare otherwise, giving SKIP.

## Errors and fallback

| Situation | Outcome |
|---|---|
| `NotApplicableError` | SKIP |
| any other exception | ERROR, with type, message and stage |
| missing optional dependency | ERROR with an install hint: the calculation did not run |
| numerical evidence too weak | INCONCLUSIVE |

There is no backend switching, retry with other parameters, tolerance relaxation or
baseline replacement. `BaselineStore` has no overwrite option at all.

## Review of the design

- `Validator` returns verdicts but raises on invalid data; only the runner maps
  exceptions to statuses. This keeps error policy in one place.
- Preliminary and post-computation checks are two methods and two functions, not layers.
- Regression has no validator of its own; it is `NumericalComparison` with a loaded
  baseline.
- A noise-free `D(h)` alone cannot detect a kink at the test point (both one-sided slopes
  average out). The slope-discontinuity term was added for this reason.
- xTB uses `tblite`, the xtb developers' library with a Python API and PyPI wheels.
- The OpenMM adapter supports only a homogeneous Lennard-Jones cluster, as required.

## Acceptance criteria

T01–T12, the V1–V4 matrix, and every boundary case in section 7.4 of the requirements
have automated tests. Unit tests pass without xTB or OpenMM installed. Integration tests
run real calculations. All examples run.

## Plan

1. Core models, interfaces, results. 2. Custom potential and validators, fault injection.
3. xTB and OpenMM. 4. Baselines and runner. 5. Quality review. 6. README, examples, report.
