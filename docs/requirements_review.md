# Requirements review

| Section | Status | Evidence |
|---|---|---|
| 1 Objective, three scenarios | done | `examples/consistency.py`, `scientific.py`, `regression.py` |
| 2 Components and principles | done | `src/scival`; stored results without a calculator: `test_runner.py` |
| 3 Data contracts, canonical units | done | `core/models.py`, `core/units.py`, `test_core.py` |
| 4.1 xTB, distorted water | done | `calculators/xtb.py`, `tests/integration/test_xtb.py` |
| 4.2 OpenMM, Ar3 | done | `calculators/openmm.py`, `tests/integration/test_openmm.py` |
| 4.3 Custom potential | done | `calculators/custom.py`, hand-calculated reference in `test_validators.py` |
| 5.1 Numerical consistency | done | `validators/comparison.py` |
| 5.2 Energy-force, translation | done | `validators/gradient.py`, `validators/invariance.py` |
| 5.3 Regression | done | `baseline.py`, reuses `NumericalComparison` |
| 6.1 to 6.3 Checks | done | `core/checks.py`, validator `precheck` |
| 6.4, 6.5 Statuses, fallback | done | `core/results.py`, `runner.py` |
| 7.2 T01 to T12 | done | `tests/e2e/test_core_functions.py` |
| 7.3 Fault injection | done | `test_fault_injection_matrix` |
| 7.4 Boundary and exception tests | done | table below |
| 7.5 Test levels | done | `tests/unit`, `tests/integration`, `tests/e2e` |
| 8, 9 Structure and engineering | done | `pyproject.toml`; NumPy is the only required dependency |
| 10 Stages and checkpoints | done | `checkpoints.md` |
| 11 Deliverables | done | README, examples, `reports/` |

| Boundary case (7.4) | Test |
|---|---|
| Unit conversion | `test_check_result_converts_compatible_units`, `test_comparison_converts_units` |
| Invalid units | `test_unknown_units`, `test_check_result_rejects` |
| Atomic counts, ordering, structures | `test_incompatible_inputs`, `test_invalid_input` |
| Force dimensions, NaN, Inf | `test_check_result_rejects` |
| Exact tolerance boundary | `test_exact_boundary_is_inclusive` |
| Inapplicable methods | `test_not_applicable`, `test_inapplicable_validator_is_skipped_without_calculating` |
| Unreliable gradients | noise, jump, kink, and step-size tests in `test_validators.py` |
| Missing or corrupted baselines | `test_missing`, `test_corrupted` |
| Backend exceptions | `test_errors_are_classified`, `test_backend_failure`, `test_backend_failures` |
| Missing dependencies | `test_missing_dependency_has_install_hint` |
| Exception isolation | `test_batch_continues_after_failures` |

## Differences from the suggested structure

- `examples/common.py` and `tests/helpers.py` were added for shared loading and test data.
- `docs/` holds the architecture, the checkpoints and this review.

## Assumptions

- "xTB" is provided by tblite, not by the `xtb` executable.
- V2 to V4 differ from V1 in `software_version`, which regression tests allow explicitly.
- For migration, xTB environment changes are simulated by perturbing real results, as the
  requirements ask. OpenMM additionally compares two real platforms.
- Incomparable results are ERROR: the status table lists invalid input there, and the numbers
  were never judged.

## Not done or not tested

- Periodic systems with a real backend, and any platform other than macOS arm64.
- No functionality named in the requirements is missing.
