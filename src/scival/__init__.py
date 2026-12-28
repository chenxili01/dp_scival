"""Scientific validation of energies and forces from atomistic calculations."""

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

__version__ = "0.1.0"

__all__ = [name for name in dir() if not name.startswith("_") and name != "core"]
