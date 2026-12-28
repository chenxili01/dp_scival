"""Backend adapters. Third-party packages are imported only when a calculation runs."""

from .custom import CustomCalculator

__all__ = ["CustomCalculator"]
