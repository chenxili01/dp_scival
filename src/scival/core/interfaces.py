"""Extension points: calculators and validators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .models import CalculationInput, CalculationResult
from .results import TestResult


@dataclass(frozen=True)
class Capabilities:
    """What a backend provides and which scientific assumptions its model should satisfy.

    These describe the *intended* model. An implementation that breaks a declared property
    is defective, which is what the validators look for.
    """

    differentiable_conservative: bool = True
    """Forces are meant to be the negative gradient of a differentiable energy."""
    translation_invariant: bool = True
    """No external field, positional restraint or other dependence on absolute position."""
    finite_difference_forces: bool = False
    """Forces are themselves finite differences of the energy."""


class Calculator(ABC):
    """Standard interface to computational software.

    ``calculate`` returns canonical units and forces (not gradients), embeds the unmodified
    input in the result, and raises on failure. Import optional packages inside
    ``calculate``, so that a missing one affects only the cases that need it.
    """

    name: str
    capabilities: Capabilities = Capabilities()

    @abstractmethod
    def calculate(self, inp: CalculationInput) -> CalculationResult:
        """Compute energy and forces."""


class Validator(ABC):
    """A validation rule together with its tolerances.

    Return a ``TestResult`` with PASS, FAIL or INCONCLUSIVE. Raise ``NotApplicableError`` when
    the method does not apply, and any other exception for invalid data.
    """

    name: str

    def precheck(
        self,
        inp: CalculationInput,
        calculator: Calculator | None,
        reference: CalculationResult | None,
    ) -> None:
        """Check applicability before anything is calculated. The default accepts all."""

    @abstractmethod
    def validate(
        self,
        result: CalculationResult,
        *,
        calculator: Calculator | None = None,
        reference: CalculationResult | None = None,
    ) -> TestResult:
        """Judge ``result``. May run ``calculator`` for additional calculations."""
