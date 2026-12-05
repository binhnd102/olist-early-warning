"""Scaffold smoke tests verifying imports, fail-loud exceptions, and raw data check."""

from __future__ import annotations

from pathlib import Path

import pytest

import src
from scripts.run_all import EXPECTED_RAW_CSVS, verify_raw_data
from src.contracts import (
    ContractViolationError,
    GrainMismatchError,
    LeakageViolationError,
    OlistContractError,
)


def test_package_version_and_exception_hierarchy() -> None:
    assert src.__version__ == "0.1.0"
    assert issubclass(LeakageViolationError, OlistContractError)
    assert issubclass(GrainMismatchError, OlistContractError)
    assert issubclass(ContractViolationError, OlistContractError)


def test_verify_raw_data_fails_loud_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing 9 raw CSV"):
        verify_raw_data(tmp_path)


def test_verify_raw_data_succeeds_with_all_nine_files(tmp_path: Path) -> None:
    for name in EXPECTED_RAW_CSVS:
        (tmp_path / name).write_text("col\n1\n", encoding="utf-8")
    resolved = verify_raw_data(tmp_path)
    assert len(resolved) == 9
