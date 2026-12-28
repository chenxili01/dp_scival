import json

import pytest
from helpers import make_input, make_result, perturbed

from scival import (
    BaselineStore,
    Calculator,
    Capabilities,
    NotApplicableError,
    Status,
    TestCase,
    TestRunner,
    Validator,
    summarize,
    write_report,
)
from scival.validators import (
    EnergyForceConsistency,
    NumericalComparison,
    TranslationalInvariance,
)

COMPARE = NumericalComparison(energy_tolerance=1e-6, force_tolerance=1e-6)
RUN = TestRunner().run_case


class Mock(Calculator):
    name = "mock"

    def __init__(self, error=None, capabilities=Capabilities(), **changes):
        self.error, self.capabilities, self.changes = error, capabilities, changes
        self.calls = 0

    def calculate(self, inp):
        self.calls += 1
        if self.error:
            raise self.error
        return make_result(inp, **self.changes)


def test_stored_results_need_no_calculator():
    (outcome,) = RUN(TestCase("stored", [COMPARE], result=make_result(), reference=make_result()))
    assert (outcome.status, outcome.case) == (Status.PASS, "stored")


def test_validators_share_one_calculation():
    mock = Mock()
    case = TestCase("c", [COMPARE, COMPARE], input=make_input(), calculator=mock, reference=make_result())
    assert [r.status for r in RUN(case)] == [Status.PASS] * 2
    assert mock.calls == 1


def test_inapplicable_validator_is_skipped_without_calculating():
    mock = Mock(capabilities=Capabilities(translation_invariant=False))
    shift = TranslationalInvariance(energy_tolerance=1, force_tolerance=1)
    (outcome,) = RUN(TestCase("c", [shift], input=make_input(), calculator=mock))
    assert (outcome.status, outcome.stage) == (Status.SKIP, "precheck")
    assert mock.calls == 0


def test_skip_does_not_affect_other_validators():
    gradient = EnergyForceConsistency(force_tolerance=1)
    case = TestCase("c", [gradient, COMPARE], result=make_result(), reference=make_result())
    assert [r.status for r in RUN(case)] == [Status.SKIP, Status.PASS]


@pytest.mark.parametrize(
    "case, stage, error",
    [
        (dict(input=make_input(), calculator=Mock(RuntimeError("crash"))), "calculation", "RuntimeError"),
        (dict(input=make_input(), calculator=Mock(energy=float("nan"))), "calculation", "ResultError"),
        (dict(input=make_input(), calculator=Mock(converged=False)), "calculation", "ConvergenceError"),
        (dict(input=lambda: make_input(symbols=("O",)), calculator=Mock()), "input", "InputError"),
        (dict(input=make_input()), "input", "InputError"),
        (dict(input=make_input(), result=make_result()), "input", "InputError"),
        (dict(), "input", "InputError"),
        (dict(result=make_result(energy=float("inf"))), "input", "ResultError"),
        (dict(result=make_result(), reference=None), "precheck", "InputError"),
        (dict(result=make_result(make_input(charge=1))), "validation", "ComparabilityError"),
    ],
)
def test_errors_are_classified(case, stage, error):
    (outcome,) = RUN(TestCase("c", [COMPARE], **{"reference": make_result(), **case}))
    assert (outcome.status, outcome.stage, outcome.error_type) == (Status.ERROR, stage, error)
    assert outcome.message


def test_batch_continues_after_failures(tmp_path):
    good = dict(result=make_result(), reference=make_result())
    cases = [
        TestCase("crash", [COMPARE], input=make_input(), calculator=Mock(OSError()), reference=make_result()),
        TestCase("no baseline", [COMPARE], result=make_result(), reference=lambda: BaselineStore(tmp_path).load("x")),
        TestCase("no validators", []),
        TestCase("fail", [COMPARE], result=perturbed(make_result(), energy=1), reference=make_result()),
        TestCase("good", [COMPARE], **good),
    ]
    results = TestRunner().run(cases)
    assert [r.case for r in results] == [c.name for c in cases]
    assert summarize(results) == {"PASS": 1, "FAIL": 1, "ERROR": 3, "SKIP": 0, "INCONCLUSIVE": 0}
    write_report(results, tmp_path / "report.json")
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["ERROR"] == 3
    assert report["results"][1]["error_type"] == "BaselineError"


def test_custom_validators_plug_in():
    class NetForce(Validator):
        name = "net_force"

        def validate(self, result, *, calculator=None, reference=None):
            raise NotApplicableError("external field")

    class Wrong(NetForce):
        def validate(self, result, **_):
            return True

    results = RUN(TestCase("c", [NetForce(), Wrong()], result=make_result()))
    assert [r.status for r in results] == [Status.SKIP, Status.ERROR]
    assert results[1].error_type == "TypeError"


def test_keyboard_interrupt_is_not_swallowed():
    with pytest.raises(KeyboardInterrupt):
        RUN(TestCase("c", [COMPARE], input=make_input(), calculator=Mock(KeyboardInterrupt()), reference=make_result()))
