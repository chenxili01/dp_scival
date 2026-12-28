# Test execution report

Recorded output of an actual run on 2026-12-28, one pytest process per level.

```text
scival 0.1.0 | Python 3.12.12 | NumPy 2.5.5 | pytest 9.2.0
tblite 0.8.0 | OpenMM 8.6.1 | Darwin arm64
```

| Level | Result |
|---|---|
| unit | 147 passed in 0.40s |
| integration | 14 passed in 1.25s |
| e2e | 19 passed in 1.74s |

Runs in other environments are listed under stage 5 in [checkpoints.md](../docs/checkpoints.md).

## Batch example

Structured output: [batch_example.json](batch_example.json). The ERROR, FAIL, SKIP and INCONCLUSIVE cases are intentional.

```text
ERROR        backend crash  [energy_force_consistency]
             broken failed: RuntimeError: simulated crash
ERROR        missing baseline  [numerical_comparison]
             baseline not found: no-such-directory/harmonic3.json
PASS         external trap  [energy_force_consistency]
             max |F + dE/dx| is 4.44e-13 ± 2.5e-11 eV/Å on atom 1 (N, 0-based index), tolerance 1e-05
SKIP         external trap  [translational_invariance]
             trap declares a dependence on absolute position
INCONCLUSIVE step too small  [energy_force_consistency]
             numerical gradient is not reliable enough to decide: max |F + dE/dx| is 0.00267 ± 0.026 eV/Å on atom 2 (O, 0-based index), tolerance 1e-05; largest error source: energy_noise. Review the step size, the energy convergence and the smoothness of the potential
FAIL         reversed forces  [energy_force_consistency]
             forces are not the negative energy gradient: max |F + dE/dx| is 19 ± 3.8e-08 eV/Å on atom 2 (O, 0-based index), tolerance 1e-05
PASS         OpenMM against analytical expression  [numerical_comparison]
             within tolerance: energy 2.08e-17 eV, max force 5.9e-17 eV/Å
PASS         OpenMM against analytical expression  [energy_force_consistency]
             max |F + dE/dx| is 1.27e-07 ± 1.3e-07 eV/Å on atom 1 (Ar, 0-based index), tolerance 1e-05
PASS         OpenMM against analytical expression  [translational_invariance]
             within tolerance: energy 1.73e-17 eV, max force 1.32e-16 eV/Å
PASS         xTB water  [energy_force_consistency]
             max |F + dE/dx| is 0.000258 ± 0.00028 eV/Å on atom 0 (O, 0-based index), tolerance 0.001
{'PASS': 5, 'FAIL': 1, 'ERROR': 2, 'SKIP': 1, 'INCONCLUSIVE': 1}
```

## unit

```text
tests/unit/test_adapters.py::test_missing_dependency_has_install_hint[calculator0-inp0-tblite] PASSED
tests/unit/test_adapters.py::test_missing_dependency_has_install_hint[calculator1-inp1-openmm] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes0] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes1] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes2] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes3] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes4] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes5] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes6] PASSED
tests/unit/test_adapters.py::test_xtb_rejects_unsupported_input[changes7] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes0] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes1] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes2] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes3] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes4] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes5] PASSED
tests/unit/test_adapters.py::test_openmm_rejects_unsupported_input[changes6] PASSED
tests/unit/test_baseline.py::test_round_trip PASSED
tests/unit/test_baseline.py::test_never_overwrites PASSED
tests/unit/test_baseline.py::test_refuses_unvalidated_or_invalid_results PASSED
tests/unit/test_baseline.py::test_invalid_names[] PASSED
tests/unit/test_baseline.py::test_invalid_names[../x] PASSED
tests/unit/test_baseline.py::test_invalid_names[a/b] PASSED
tests/unit/test_baseline.py::test_invalid_names[.hidden] PASSED
tests/unit/test_baseline.py::test_invalid_names[None] PASSED
tests/unit/test_baseline.py::test_missing PASSED
tests/unit/test_baseline.py::test_corrupted[<lambda>0] PASSED
tests/unit/test_baseline.py::test_corrupted[<lambda>1] PASSED
tests/unit/test_baseline.py::test_corrupted[<lambda>2] PASSED
tests/unit/test_baseline.py::test_corrupted[apply0] PASSED
tests/unit/test_baseline.py::test_corrupted[apply1] PASSED
tests/unit/test_baseline.py::test_corrupted[apply2] PASSED
tests/unit/test_baseline.py::test_corrupted[apply3] PASSED
tests/unit/test_baseline.py::test_corrupted[apply4] PASSED
tests/unit/test_baseline.py::test_corrupted[apply5] PASSED
tests/unit/test_baseline.py::test_corrupted[apply6] PASSED
tests/unit/test_baseline.py::test_corrupted[apply7] PASSED
tests/unit/test_baseline.py::test_corrupted[apply8] PASSED
tests/unit/test_baseline.py::test_corrupted[apply9] PASSED
tests/unit/test_core.py::test_unit_factors_against_published_values PASSED
tests/unit/test_core.py::test_unknown_units[parsec] PASSED
tests/unit/test_core.py::test_unknown_units[] PASSED
tests/unit/test_core.py::test_unknown_units[None] PASSED
tests/unit/test_core.py::test_unknown_units[EV] PASSED
tests/unit/test_core.py::test_invalid_input[changes0] PASSED
tests/unit/test_core.py::test_invalid_input[changes1] PASSED
tests/unit/test_core.py::test_invalid_input[changes2] PASSED
tests/unit/test_core.py::test_invalid_input[changes3] PASSED
tests/unit/test_core.py::test_invalid_input[changes4] PASSED
tests/unit/test_core.py::test_invalid_input[changes5] PASSED
tests/unit/test_core.py::test_invalid_input[changes6] PASSED
tests/unit/test_core.py::test_invalid_input[changes7] PASSED
tests/unit/test_core.py::test_invalid_input[changes8] PASSED
tests/unit/test_core.py::test_invalid_input[changes9] PASSED
tests/unit/test_core.py::test_invalid_input[changes10] PASSED
tests/unit/test_core.py::test_invalid_input[changes11] PASSED
tests/unit/test_core.py::test_invalid_input[changes12] PASSED
tests/unit/test_core.py::test_invalid_input[changes13] PASSED
tests/unit/test_core.py::test_invalid_input[changes14] PASSED
tests/unit/test_core.py::test_invalid_input[changes15] PASSED
tests/unit/test_core.py::test_input_is_an_unmodified_read_only_copy PASSED
tests/unit/test_core.py::test_json_round_trip_is_exact PASSED
tests/unit/test_core.py::test_input_from_dict_converts_and_requires_units PASSED
tests/unit/test_core.py::test_check_result_converts_compatible_units PASSED
tests/unit/test_core.py::test_check_result_rejects[changes0-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes1-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes2-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes3-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes4-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes5-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes6-UnitError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes7-UnitError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes8-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes9-ResultError] PASSED
tests/unit/test_core.py::test_check_result_rejects[changes10-ConvergenceError] PASSED
tests/unit/test_core.py::test_nan_message_names_the_atom PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes0-atom counts] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes1-atom 0] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes2-structures differ] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes3-charge] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes4-cells] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes5-bonds] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes6-method] PASSED
tests/unit/test_core.py::test_incompatible_inputs[changes7-parameters\\.k] PASSED
tests/unit/test_core.py::test_allowed_differences PASSED
tests/unit/test_core.py::test_energy_definition_must_match PASSED
tests/unit/test_core.py::test_evaluate_detects_modified_input PASSED
tests/unit/test_core.py::test_test_result_json_is_strict PASSED
tests/unit/test_runner.py::test_stored_results_need_no_calculator PASSED
tests/unit/test_runner.py::test_validators_share_one_calculation PASSED
tests/unit/test_runner.py::test_inapplicable_validator_is_skipped_without_calculating PASSED
tests/unit/test_runner.py::test_skip_does_not_affect_other_validators PASSED
tests/unit/test_runner.py::test_errors_are_classified[case0-calculation-RuntimeError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case1-calculation-ResultError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case2-calculation-ConvergenceError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case3-input-InputError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case4-input-InputError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case5-input-InputError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case6-input-InputError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case7-input-ResultError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case8-precheck-InputError] PASSED
tests/unit/test_runner.py::test_errors_are_classified[case9-validation-ComparabilityError] PASSED
tests/unit/test_runner.py::test_batch_continues_after_failures PASSED
tests/unit/test_runner.py::test_custom_validators_plug_in PASSED
tests/unit/test_runner.py::test_keyboard_interrupt_is_not_swallowed PASSED
tests/unit/test_validators.py::test_harmonic_matches_hand_calculation PASSED
tests/unit/test_validators.py::test_custom_unit_and_gradient_conversion PASSED
tests/unit/test_validators.py::test_metrics_by_hand PASSED
tests/unit/test_validators.py::test_tolerances[0-0-PASS] PASSED
tests/unit/test_validators.py::test_tolerances[5e-05-0.0005-PASS] PASSED
tests/unit/test_validators.py::test_tolerances[-0.0002-0-FAIL] PASSED
tests/unit/test_validators.py::test_tolerances[0-0.002-FAIL] PASSED
tests/unit/test_validators.py::test_exact_boundary_is_inclusive PASSED
tests/unit/test_validators.py::test_rmse_tolerance PASSED
tests/unit/test_validators.py::test_comparison_converts_units PASSED
tests/unit/test_validators.py::test_comparison_rejects_invalid_data PASSED
tests/unit/test_validators.py::test_invalid_tolerance[-1] PASSED
tests/unit/test_validators.py::test_invalid_tolerance[nan] PASSED
tests/unit/test_validators.py::test_invalid_tolerance[inf] PASSED
tests/unit/test_validators.py::test_invalid_tolerance[x] PASSED
tests/unit/test_validators.py::test_invalid_tolerance[None] PASSED
tests/unit/test_validators.py::test_fault_injection_matrix[V1-PASS-PASS-PASS] PASSED
tests/unit/test_validators.py::test_fault_injection_matrix[V2-FAIL-PASS-FAIL] PASSED
tests/unit/test_validators.py::test_fault_injection_matrix[V3-PASS-FAIL-FAIL] PASSED
tests/unit/test_validators.py::test_fault_injection_matrix[V4-PASS-PASS-FAIL] PASSED
tests/unit/test_validators.py::test_gradient_localizes_a_force_error PASSED
tests/unit/test_validators.py::test_truncation_estimate_covers_the_true_error PASSED
tests/unit/test_validators.py::test_too_large_step_is_inconclusive_not_fail PASSED
tests/unit/test_validators.py::test_noisy_energy_is_inconclusive PASSED
tests/unit/test_validators.py::test_too_small_step_is_inconclusive PASSED
tests/unit/test_validators.py::test_energy_jump_is_inconclusive PASSED
tests/unit/test_validators.py::test_kink_at_the_test_point_is_inconclusive PASSED
tests/unit/test_validators.py::test_step_scan_is_reported_but_does_not_decide PASSED
tests/unit/test_validators.py::test_invalid_step[0] PASSED
tests/unit/test_validators.py::test_invalid_step[-0.001] PASSED
tests/unit/test_validators.py::test_invalid_step[nan] PASSED
tests/unit/test_validators.py::test_translation_deviation_matches_theory PASSED
tests/unit/test_validators.py::test_invalid_translation[vector0] PASSED
tests/unit/test_validators.py::test_invalid_translation[vector1] PASSED
tests/unit/test_validators.py::test_invalid_translation[vector2] PASSED
tests/unit/test_validators.py::test_invalid_translation[abc] PASSED
tests/unit/test_validators.py::test_translation_lost_to_rounding PASSED
tests/unit/test_validators.py::test_not_applicable[validator0-capabilities0] PASSED
tests/unit/test_validators.py::test_not_applicable[validator1-capabilities1] PASSED
tests/unit/test_validators.py::test_not_applicable[validator2-capabilities2] PASSED
tests/unit/test_validators.py::test_stored_result_must_match_the_calculator[validator0] PASSED
tests/unit/test_validators.py::test_stored_result_must_match_the_calculator[validator1] PASSED
============================= 147 passed in 0.40s ==============================
```

## integration

```text
tests/integration/test_openmm.py::test_matches_analytical_reference PASSED
tests/integration/test_openmm.py::test_dimer_by_hand PASSED
tests/integration/test_openmm.py::test_scientific_validation PASSED
tests/integration/test_openmm.py::test_platform_change_is_a_real_environment_change PASSED
tests/integration/test_openmm.py::test_backend_failures PASSED
tests/integration/test_xtb.py::test_energy_matches_tblite_documentation PASSED
tests/integration/test_xtb.py::test_units_sign_and_order_against_raw_tblite PASSED
tests/integration/test_xtb.py::test_atom_order_is_preserved PASSED
tests/integration/test_xtb.py::test_scientific_validation[GFN2-xTB] PASSED
tests/integration/test_xtb.py::test_scientific_validation[GFN1-xTB] PASSED
tests/integration/test_xtb.py::test_forces_match_the_free_energy_at_high_electronic_temperature PASSED
tests/integration/test_xtb.py::test_radical_cation_needs_the_right_multiplicity PASSED
tests/integration/test_xtb.py::test_unconverged_scf PASSED
tests/integration/test_xtb.py::test_backend_failure PASSED
============================== 14 passed in 1.25s ==============================
```

## e2e

```text
tests/e2e/test_core_functions.py::test_t01_actual_xtb_calculation PASSED
tests/e2e/test_core_functions.py::test_t02_actual_openmm_calculation PASSED
tests/e2e/test_core_functions.py::test_t03_identical_results PASSED
tests/e2e/test_core_functions.py::test_t04_perturbation_within_tolerance PASSED
tests/e2e/test_core_functions.py::test_t05_energy_beyond_tolerance PASSED
tests/e2e/test_core_functions.py::test_t06_force_error_is_localized[0-O] PASSED
tests/e2e/test_core_functions.py::test_t06_force_error_is_localized[1-H] PASSED
tests/e2e/test_core_functions.py::test_t06_force_error_is_localized[2-H] PASSED
tests/e2e/test_core_functions.py::test_t07_to_t10_scientific_checks[T07] PASSED
tests/e2e/test_core_functions.py::test_t07_to_t10_scientific_checks[T08] PASSED
tests/e2e/test_core_functions.py::test_t07_to_t10_scientific_checks[T09] PASSED
tests/e2e/test_core_functions.py::test_t07_to_t10_scientific_checks[T10] PASSED
tests/e2e/test_core_functions.py::test_t11_t12_regression[T11] PASSED
tests/e2e/test_core_functions.py::test_t11_t12_regression[T12] PASSED
tests/e2e/test_core_functions.py::test_xtb_regression_against_a_stored_baseline PASSED
tests/e2e/test_examples.py::test_consistency PASSED
tests/e2e/test_examples.py::test_scientific PASSED
tests/e2e/test_examples.py::test_regression PASSED
tests/e2e/test_examples.py::test_batch PASSED
============================== 19 passed in 1.74s ==============================
```
