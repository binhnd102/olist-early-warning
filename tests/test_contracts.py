"""TDD suite for code-enforced Feature Glossary, checkpoints, bounds, and leakage blocking."""

from __future__ import annotations

import pandas as pd
import pytest

from src.contracts.exceptions import ContractViolationError, LeakageViolationError
from src.contracts.feature_glossary import (
    FEATURE_GLOSSARY,
    Checkpoint,
    FeaturePolicy,
    enforce_contract,
    select_features,
    validate_mart_schema,
)
from src.contracts.feature_sets import (
    T0_BASE_FEATURES,
    T0_PRUNED_FEATURES,
    T1_BASE_FEATURES,
    T1_PRUNED_FEATURES,
    extract_feature_set,
)


def test_glossary_excludes_empirical_bayes_features_by_default() -> None:
    """Verify base mart glossary spares Empirical Bayes columns (enum exists for extensibility)."""
    eb_cols = [
        name
        for name, spec in FEATURE_GLOSSARY.items()
        if spec.policy == FeaturePolicy.EMPIRICAL_BAYES
    ]
    assert eb_cols == []


def test_enforce_contract_blocks_t2_and_raw_leaky_columns() -> None:
    df_with_raw_leak = pd.DataFrame(
        {
            "promised_eta_days": [10.0],
            "order_delivered_customer_date": pd.to_datetime(["2018-03-10"]),
        }
    )
    with pytest.raises(LeakageViolationError, match="order_delivered_customer_date"):
        enforce_contract(df_with_raw_leak, max_checkpoint=Checkpoint.T1)

    df_with_target = pd.DataFrame(
        {
            "promised_eta_days": [10.0],
            "y_angry": [1],
        }
    )
    with pytest.raises(LeakageViolationError, match="y_angry"):
        enforce_contract(df_with_target, max_checkpoint=Checkpoint.T1)


def test_enforce_contract_blocks_t1_columns_when_scoring_at_t0() -> None:
    df_t1_in_t0 = pd.DataFrame(
        {
            "promised_eta_days": [10.0],
            "seller_handoff_delay_days": [2.5],
        }
    )
    with pytest.raises(LeakageViolationError, match="seller_handoff_delay_days"):
        enforce_contract(df_t1_in_t0, max_checkpoint=Checkpoint.T0)

    # Same dataframe passes cleanly when max_checkpoint is T1
    clean_t1 = enforce_contract(df_t1_in_t0, max_checkpoint=Checkpoint.T1)
    assert list(clean_t1.columns) == ["promised_eta_days", "seller_handoff_delay_days"]


def test_enforce_contract_rejects_unregistered_null_and_out_of_bounds_values() -> None:
    # 1. Unregistered column
    with pytest.raises(ContractViolationError, match="unregistered"):
        enforce_contract(pd.DataFrame({"mystery_feature": [1.0]}), max_checkpoint=Checkpoint.T0)

    # 2. Null in non-nullable column
    with pytest.raises(ContractViolationError, match="promised_eta_days"):
        enforce_contract(
            pd.DataFrame({"promised_eta_days": [None]}),
            max_checkpoint=Checkpoint.T0,
        )

    # 3. Value outside [min_val, max_val] bounds
    with pytest.raises(ContractViolationError, match="purchase_hour"):
        enforce_contract(
            pd.DataFrame({"purchase_hour": [29]}),
            max_checkpoint=Checkpoint.T0,
        )


def test_select_features_slices_t0_and_t1_subsets_cleanly() -> None:
    mini_mart = pd.DataFrame(
        {
            "order_id": ["o1"],
            "promised_eta_days": [12.0],
            "seller_handoff_delay_days": [-1.0],
            "y_angry": [0],
        }
    )
    x_t0 = select_features(mini_mart, max_checkpoint=Checkpoint.T0)
    assert list(x_t0.columns) == ["promised_eta_days"]

    x_t1 = select_features(mini_mart, max_checkpoint=Checkpoint.T1)
    assert list(x_t1.columns) == ["promised_eta_days", "seller_handoff_delay_days"]


def test_validate_mart_schema_rejects_missing_columns() -> None:
    incomplete = pd.DataFrame({"order_id": ["o1"]})
    with pytest.raises(ContractViolationError, match="Missing registered mart column"):
        validate_mart_schema(incomplete, expected_rows=1)


def test_explicit_feature_sets_are_registered_and_checkpoint_enforced() -> None:
    assert "has_items" not in T0_BASE_FEATURES
    assert len(T0_BASE_FEATURES) == 28
    assert len(T1_BASE_FEATURES) == 33
    assert len(T0_PRUNED_FEATURES) == 22
    assert len(T1_PRUNED_FEATURES) == 29
    for col in T0_BASE_FEATURES:
        assert FEATURE_GLOSSARY[col].checkpoint == Checkpoint.T0

    mini = pd.DataFrame(
        {
            "promised_eta_days": [10.0],
            "seller_handoff_delay_days": [1.5],
        }
    )
    with pytest.raises(LeakageViolationError, match="seller_handoff_delay_days"):
        extract_feature_set(
            mini,
            features=("promised_eta_days", "seller_handoff_delay_days"),
            max_checkpoint=Checkpoint.T0,
        )
    ok = extract_feature_set(
        mini,
        features=("promised_eta_days", "seller_handoff_delay_days"),
        max_checkpoint=Checkpoint.T1,
    )
    assert list(ok.columns) == ["promised_eta_days", "seller_handoff_delay_days"]
