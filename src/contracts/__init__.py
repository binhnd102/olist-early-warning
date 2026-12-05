"""Contracts package: feature glossary, domain exceptions, and protocols."""

from __future__ import annotations

from src.contracts.exceptions import (
    ContractViolationError,
    GrainMismatchError,
    LeakageViolationError,
    OlistContractError,
)
from src.contracts.feature_glossary import (
    FEATURE_GLOSSARY,
    FORBIDDEN_RAW_T2_COLUMNS,
    Checkpoint,
    FeaturePolicy,
    FeatureSpec,
    enforce_contract,
    select_features,
    validate_mart_schema,
)
from src.contracts.protocols import FeatureBuilder, StagingTables

__all__ = [
    "Checkpoint",
    "ContractViolationError",
    "FEATURE_GLOSSARY",
    "FORBIDDEN_RAW_T2_COLUMNS",
    "FeatureBuilder",
    "FeaturePolicy",
    "FeatureSpec",
    "GrainMismatchError",
    "LeakageViolationError",
    "OlistContractError",
    "StagingTables",
    "enforce_contract",
    "select_features",
    "validate_mart_schema",
]
