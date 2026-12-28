"""Test cases and their sequential execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence, TypeVar, Union

from .core.checks import check_result, evaluate
from .core.errors import InputError, NotApplicableError
from .core.interfaces import Calculator, Validator
from .core.models import CalculationInput, CalculationResult
from .core.results import Status, TestResult

T = TypeVar("T")
Lazy = Union[T, Callable[[], T]]
"""A value, or a function without arguments that the runner calls to obtain it."""


@dataclass
class TestCase:
    """What to calculate and how to judge it.

    Give either ``result`` (validate an existing result) or ``input`` with ``calculator``.
    With ``result``, ``calculator`` is needed only by validators that calculate more.
    ``validators`` are configured instances and carry the tolerances; they share one
    calculation. ``input``, ``result`` and ``reference`` may be functions, for example
    ``lambda: store.load("water")``; failures in them are then isolated to this case.
    """

    __test__ = False  # not a pytest class

    name: str
    validators: Sequence[Validator]
    input: Lazy[CalculationInput] | None = None
    calculator: Calculator | None = None
    result: Lazy[CalculationResult] | None = None
    reference: Lazy[CalculationResult] | None = None


class TestRunner:
    """Run test cases one after another.

    Every validator of every case yields exactly one ``TestResult``. Exceptions become ERROR,
    or SKIP for ``NotApplicableError``, and never stop the batch. The runner makes no
    scientific decisions, does not retry, and changes neither inputs nor tolerances.
    """

    __test__ = False

    def run(self, cases: Iterable[TestCase]) -> list[TestResult]:
        """Run all cases in order."""
        return [result for case in cases for result in self.run_case(case)]

    def run_case(self, case: TestCase) -> list[TestResult]:
        """Run one case and return its results in the order of its validators."""
        validators = list(case.validators)
        if not validators:
            error = InputError("test case has no validators")
            return [_from_exception(case, "none", "input", error)]

        outcomes: dict[int, TestResult] = {}
        stage = "input"
        try:
            reference = _resolve(case.reference)
            result = _resolve(case.result)
            if result is not None:
                if case.input is not None:
                    raise InputError("give either input or result, not both")
                result = check_result(result)
                inp = result.input
            else:
                inp = _resolve(case.input)
                if inp is None or case.calculator is None:
                    raise InputError("give a result, or an input together with a calculator")

            for i, validator in enumerate(validators):
                try:
                    validator.precheck(inp, case.calculator, reference)
                except Exception as exc:
                    outcomes[i] = _from_exception(case, validator.name, "precheck", exc)

            if result is None and len(outcomes) < len(validators):
                stage = "calculation"
                result = evaluate(case.calculator, inp)
        except Exception as exc:
            for i, validator in enumerate(validators):
                outcomes.setdefault(i, _from_exception(case, validator.name, stage, exc))

        for i, validator in enumerate(validators):
            if i in outcomes:
                continue
            try:
                outcome = validator.validate(
                    result, calculator=case.calculator, reference=reference
                )
                if not isinstance(outcome, TestResult):
                    raise TypeError(f"validator returned {type(outcome).__name__}, not TestResult")
                outcome.case = case.name
                outcome.details["calculation"] = _provenance(result)
                if reference is not None:
                    outcome.details["reference"] = _provenance(reference)
                outcomes[i] = outcome
            except Exception as exc:
                outcomes[i] = _from_exception(case, validator.name, "validation", exc)
        return [outcomes[i] for i in range(len(validators))]


def _resolve(value: Lazy[T] | None) -> T | None:
    return value() if callable(value) else value


def _provenance(result: CalculationResult) -> dict:
    return {
        "backend": result.backend,
        "software_version": result.software_version,
        "method": result.input.method,
        "parameters": result.parameters,
        "environment": result.environment,
    }


def _from_exception(case: TestCase, validator: str, stage: str, exc: Exception) -> TestResult:
    return TestResult(
        validator=validator,
        status=Status.SKIP if isinstance(exc, NotApplicableError) else Status.ERROR,
        message=str(exc) or repr(exc),
        case=case.name,
        stage=stage,
        error_type=type(exc).__name__,
    )
