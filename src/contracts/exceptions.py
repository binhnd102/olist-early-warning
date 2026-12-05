"""Domain exceptions for fail-loud data, grain, and leakage contracts."""

from __future__ import annotations


class OlistContractError(Exception):
    """Base error for data and feature contract violations."""


class LeakageViolationError(OlistContractError):
    """Raised when post-cutoff (T2) or future columns enter a model feature matrix."""


class GrainMismatchError(OlistContractError):
    """Raised when a join or aggregation violates exact 1-row-per-order grain."""


class ContractViolationError(OlistContractError):
    """Raised when schema, dtype, nullability, or value bounds fail validation."""
