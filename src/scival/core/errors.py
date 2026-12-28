"""Exceptions. The runner maps NotApplicableError to SKIP and everything else to ERROR."""


class ScivalError(Exception):
    """Base class of all SDK errors."""


class InputError(ScivalError):
    """Invalid or unsupported input or configuration."""


class UnitError(InputError):
    """Unknown unit."""


class ResultError(ScivalError):
    """A calculation result is incomplete or invalid."""


class ComparabilityError(ScivalError):
    """Two results cannot be meaningfully compared."""


class CalculationError(ScivalError):
    """The computational backend failed."""


class ConvergenceError(CalculationError):
    """The backend did not converge."""


class DependencyError(ScivalError):
    """An optional dependency is not installed."""


class BaselineError(ScivalError):
    """A baseline is missing, corrupted, or would be overwritten."""


class NotApplicableError(ScivalError):
    """The validation method does not apply to this backend or system."""
