from dataclasses import replace

import numpy as np
import pytest
from helpers import load_input, make_input, make_result, perturbed
from potentials.harmonic import harmonic_calculator

from scival import (
    Capabilities,
    ComparabilityError,
    InputError,
    NotApplicableError,
    ResultError,
    Status,
    UnitError,
)
from scival.calculators import CustomCalculator
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)

INP = load_input("harmonic3.json")
COMPARE = NumericalComparison(energy_tolerance=1e-4, force_tolerance=1e-3)
GRADIENT = EnergyForceConsistency(force_tolerance=1e-5)
TRANSLATION = TranslationalInvariance(energy_tolerance=1e-9, force_tolerance=1e-9)


def custom(potential, **kwargs):
    return CustomCalculator(potential, name="test", version="1", energy_definition="e", **kwargs)


def run(validator, calculator, inp=INP):
    return validator.validate(calculator.calculate(inp), calculator=calculator)


# --- custom potential -----------------------------------------------------------------------


def test_harmonic_matches_hand_calculation():
    # Pair distances 3, 4, 5 Å with r0 = 2 Å, k = 2 eV/Å^2: stretches 1, 2, 3.
    # E = 1 + 4 + 9. Pair tensions are 2, 4 and 6 eV/Å; bond 1-2 points along (-3, 4)/5.
    result = harmonic_calculator().calculate(INP)
    assert result.energy == pytest.approx(14.0, abs=1e-12)
    expected = [[2, 4, 0], [-2 - 3.6, 4.8, 0], [3.6, -4 - 4.8, 0]]
    np.testing.assert_allclose(result.forces, expected, atol=1e-12)


def test_custom_unit_and_gradient_conversion():
    def gradient_in_kj_per_nm(inp):
        return 96.4853321233, np.full((3, 3), 964.853321233)

    result = custom(
        gradient_in_kj_per_nm, energy_unit="kJ/mol", force_unit="kJ/mol/nm", returns_gradient=True
    ).calculate(INP)
    assert result.energy == pytest.approx(1.0, rel=1e-10)
    np.testing.assert_allclose(result.forces, -1.0, rtol=1e-10)


# --- comparison -----------------------------------------------------------------------------


def test_metrics_by_hand():
    a = make_result()
    b = perturbed(perturbed(a, energy=-0.5), atom=2, force=(3, 0, 4))
    b = perturbed(b, atom=1, force=(0, 1, 0))
    m = NumericalComparison(energy_tolerance=1, force_tolerance=10).validate(b, reference=a).metrics
    assert m["energy_abs_deviation_eV"] == 0.5
    assert m["force_deviation_vectors_eV_per_A"] == [[0, 0, 0], [0, 1, 0], [3, 0, 4]]
    assert m["force_deviation_per_atom_eV_per_A"] == [0, 1, 5]
    assert m["max_force_deviation_eV_per_A"] == 5
    assert (m["max_force_deviation_atom_index"], m["max_force_deviation_element"]) == (2, "H")
    assert m["force_rmse_eV_per_A"] == pytest.approx(np.sqrt(26 / 9))


@pytest.mark.parametrize(
    "energy, force, status",
    [
        (0, 0, Status.PASS),
        (5e-5, 5e-4, Status.PASS),
        (-2e-4, 0, Status.FAIL),
        (0, 2e-3, Status.FAIL),
    ],
)
def test_tolerances(energy, force, status):
    a = make_result()
    assert COMPARE.validate(perturbed(a, energy, 1, (0, force, 0)), reference=a).status is status


def test_exact_boundary_is_inclusive():
    # Powers of two make the deviation exactly representable.
    a = make_result()
    b = perturbed(a, energy=0.25, atom=1, force=(0.125, 0, 0))
    exact = NumericalComparison(energy_tolerance=0.25, force_tolerance=0.125)
    assert exact.validate(b, reference=a).status is Status.PASS
    for tolerances in (
        dict(energy_tolerance=np.nextafter(0.25, 0), force_tolerance=0.125),
        dict(energy_tolerance=0.25, force_tolerance=np.nextafter(0.125, 0)),
    ):
        assert NumericalComparison(**tolerances).validate(b, reference=a).status is Status.FAIL


def test_rmse_tolerance():
    a = make_result()
    strict = NumericalComparison(energy_tolerance=1, force_tolerance=1, rmse_tolerance=0.1)
    result = strict.validate(perturbed(a, force=(0.9, 0, 0)), reference=a)
    assert result.status is Status.FAIL and "RMSE" in result.message


def test_comparison_converts_units():
    a = make_result(energy=1.0, forces=np.ones((3, 3)))
    b = replace(a, energy=1000.0, forces=np.full((3, 3), 1e4), energy_unit="meV", force_unit="meV/nm")
    result = COMPARE.validate(b, reference=a)
    assert result.status is Status.PASS
    assert result.details["original_units"]["candidate"] == ["meV", "meV/nm"]


def test_comparison_rejects_invalid_data():
    a = make_result()
    with pytest.raises(UnitError):
        COMPARE.validate(replace(a, energy_unit="?"), reference=a)
    with pytest.raises(ResultError):
        COMPARE.validate(replace(a, energy=np.nan), reference=a)
    with pytest.raises(ComparabilityError):
        COMPARE.validate(make_result(make_input(symbols=("H", "O", "H"))), reference=a)
    with pytest.raises(InputError, match="reference"):
        COMPARE.validate(a)
    huge = replace(a, energy=1.7e308)
    with pytest.raises(ResultError, match="overflow"):
        COMPARE.validate(huge, reference=replace(a, energy=-1.7e308))


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, "x", None])
def test_invalid_tolerance(value):
    with pytest.raises(InputError):
        NumericalComparison(energy_tolerance=value, force_tolerance=1)


# --- fault injection ------------------------------------------------------------------------

P, F = Status.PASS, Status.FAIL


@pytest.mark.parametrize(
    "version, gradient, translation, regression",
    [("V1", P, P, P), ("V2", F, P, F), ("V3", P, F, F), ("V4", P, P, F)],
)
def test_fault_injection_matrix(version, gradient, translation, regression):
    baseline = harmonic_calculator("V1").calculate(INP)
    calculator = harmonic_calculator(version)
    result = calculator.calculate(INP)
    compare = NumericalComparison(
        energy_tolerance=1e-4, force_tolerance=1e-3, allowed_differences=["software_version"]
    )
    assert GRADIENT.validate(result, calculator=calculator).status is gradient
    assert TRANSLATION.validate(result, calculator=calculator).status is translation
    assert compare.validate(result, reference=baseline).status is regression


# --- gradient -------------------------------------------------------------------------------


def test_gradient_localizes_a_force_error():
    def faulty(inp):
        energy, forces = harmonic_calculator().potential(inp)
        forces[2, 1] += 0.01
        return energy, forces

    result = run(GRADIENT, custom(faulty))
    assert result.status is Status.FAIL
    assert result.metrics["max_residual_atom_index"] == 2
    assert result.metrics["max_residual_eV_per_A"] == pytest.approx(0.01, rel=1e-3)


def quartic(inp):
    return (inp.positions**4).sum(), -4 * inp.positions**3


def test_truncation_estimate_covers_the_true_error():
    # d(x^4)/dx by central differences is too large by exactly 4 x h^2.
    step = 0.1
    result = run(EnergyForceConsistency(force_tolerance=10, step=step), custom(quartic))
    true_error = 4 * 4.0 * step**2
    assert result.metrics["max_residual_eV_per_A"] == pytest.approx(true_error, rel=1e-6)
    assert result.details["error_estimates_eV_per_A"]["truncation"] == pytest.approx(true_error, rel=1e-6)


def test_too_large_step_is_inconclusive_not_fail():
    result = run(EnergyForceConsistency(force_tolerance=1e-3, step=0.1), custom(quartic))
    assert result.status is Status.INCONCLUSIVE
    assert "truncation" in result.message


def test_noisy_energy_is_inconclusive():
    def rounded(inp):  # energies as printed with four decimals
        energy, forces = harmonic_calculator().potential(inp)
        return round(energy, 4), forces

    noisy = EnergyForceConsistency(force_tolerance=1e-3, energy_noise=5e-5)
    result = run(noisy, custom(rounded))
    assert result.status is Status.INCONCLUSIVE


def test_too_small_step_is_inconclusive():
    result = run(EnergyForceConsistency(force_tolerance=1e-5, step=1e-12), harmonic_calculator())
    assert result.status is Status.INCONCLUSIVE


def test_energy_jump_is_inconclusive():
    def jump(inp):
        return float(inp.positions[0, 0] >= 0), np.zeros((3, 3))

    assert run(GRADIENT, custom(jump)).status is Status.INCONCLUSIVE


def test_kink_at_the_test_point_is_inconclusive():
    # Central differences of |x| at 0 are exactly 0 and would agree with a zero force.
    def kink(inp):
        return abs(inp.positions[0, 0]), np.zeros((3, 3))

    result = run(GRADIENT, custom(kink))
    assert result.status is Status.INCONCLUSIVE
    assert result.details["error_estimates_eV_per_A"]["slope_discontinuity"] == pytest.approx(1)


def test_step_scan_is_reported_but_does_not_decide():
    calculator = custom(quartic)
    kwargs = dict(force_tolerance=1e-3, step=0.1)
    plain = run(EnergyForceConsistency(**kwargs), calculator)
    scan = run(EnergyForceConsistency(**kwargs, diagnostic_steps=[1e-2, 1e-3]), calculator)
    assert scan.status is plain.status is Status.INCONCLUSIVE
    assert [s["step_A"] for s in scan.details["step_scan"]] == [1e-2, 1e-3]
    assert scan.details["step_scan"][1]["max_residual_eV_per_A"] < 1e-3


@pytest.mark.parametrize("step", [0, -1e-3, np.nan])
def test_invalid_step(step):
    with pytest.raises(InputError):
        EnergyForceConsistency(force_tolerance=1, step=step)


# --- translation ----------------------------------------------------------------------------


def test_translation_deviation_matches_theory():
    # V3 adds a/2 sum |x|^2, so a shift t changes E by a (t . sum x + N |t|^2 / 2) and F by -a t.
    t, a = np.array([1.3, -0.7, 2.1]), 0.05
    m = run(TRANSLATION, harmonic_calculator("V3")).metrics
    expected = a * (t @ INP.positions.sum(axis=0) + 1.5 * t @ t)
    assert m["energy_abs_deviation_eV"] == pytest.approx(abs(expected))
    assert m["max_force_deviation_eV_per_A"] == pytest.approx(a * np.linalg.norm(t))


@pytest.mark.parametrize("vector", [(0, 0, 0), (1, 2), (np.nan, 0, 0), "abc"])
def test_invalid_translation(vector):
    with pytest.raises(InputError):
        TranslationalInvariance(energy_tolerance=1, force_tolerance=1, translation=vector)


def test_translation_lost_to_rounding():
    far = INP.with_positions(INP.positions + 1e16)
    with pytest.raises(InputError, match="rounding"):
        TRANSLATION.validate(make_result(far), calculator=harmonic_calculator())


# --- applicability --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "validator, capabilities",
    [
        (GRADIENT, Capabilities(differentiable_conservative=False)),
        (GRADIENT, Capabilities(finite_difference_forces=True)),
        (TRANSLATION, Capabilities(translation_invariant=False)),
    ],
)
def test_not_applicable(validator, capabilities):
    with pytest.raises(NotApplicableError):
        run(validator, custom(quartic, capabilities=capabilities))


@pytest.mark.parametrize("validator", [GRADIENT, TRANSLATION])
def test_stored_result_must_match_the_calculator(validator):
    stored = harmonic_calculator("V1").calculate(INP)
    assert validator.validate(stored, calculator=harmonic_calculator("V1")).status is Status.PASS
    with pytest.raises(ComparabilityError):
        validator.validate(stored, calculator=harmonic_calculator("V4"))
    with pytest.raises(NotApplicableError):
        validator.validate(stored)
