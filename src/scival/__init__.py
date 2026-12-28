"""Scientific validation of energies and forces from atomistic calculations."""

from .baseline import BaselineStore
from .core.checks import check_comparable, check_result, evaluate
from .core.errors import (
    BaselineError,
    CalculationError,
    ComparabilityError,
    ConvergenceError,
    DependencyError,
    InputError,
    NotApplicableError,
    ResultError,
    ScivalError,
    UnitError,
)
from .core.interfaces import Calculator, Capabilities, Validator
from .core.models import CalculationInput, CalculationResult, runtime_environment
from .core.results import Status, TestResult, summarize, write_report
from .runner import TestCase, TestRunner

__version__ = "0.1.0"

__all__ = [
    "BaselineError",
    "BaselineStore",
    "CalculationError",
    "CalculationInput",
    "CalculationResult",
    "Calculator",
    "Capabilities",
    "ComparabilityError",
    "ConvergenceError",
    "DependencyError",
    "InputError",
    "NotApplicableError",
    "ResultError",
    "ScivalError",
    "Status",
    "TestCase",
    "TestResult",
    "TestRunner",
    "UnitError",
    "Validator",
    "check_comparable",
    "check_result",
    "evaluate",
    "runtime_environment",
    "summarize",
    "write_report",
]
