"""Chronological Train / Validation / Test splitting with strict temporal leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd

from src.contracts.exceptions import (
    ContractViolationError,
    GrainMismatchError,
    LeakageViolationError,
)


class SplitName(StrEnum):
    """Canonical chronological split names."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class ChronologicalSplitConfig:
    """Cutoff dates anchoring strict chronological splits (default matches Studio spec)."""

    val_start: str = "2018-03-01"
    test_start: str = "2018-05-01"
    timestamp_col: str = "order_purchase_timestamp"

    def __post_init__(self) -> None:
        val_ts = pd.Timestamp(self.val_start)
        test_ts = pd.Timestamp(self.test_start)
        if val_ts >= test_ts:
            msg = (
                f"Invalid split cutoffs: val_start ({self.val_start}) "
                f"must be strictly earlier than test_start ({self.test_start})"
            )
            raise ContractViolationError(msg)


@dataclass(frozen=True, slots=True)
class ChronologicalSplits:
    """Validated, strictly ordered, pairwise-disjoint Train / Val / Test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    config: ChronologicalSplitConfig


def _validate_split_integrity(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    timestamp_col: str,
) -> None:
    for name, part in (("train", train), ("val", val), ("test", test)):
        if part.empty:
            msg = f"Chronological split '{name}' is empty — check cutoff dates"
            raise ContractViolationError(msg)
        if "order_id" not in part.columns or timestamp_col not in part.columns:
            msg = f"Split '{name}' missing 'order_id' or '{timestamp_col}'"
            raise ContractViolationError(msg)

    ids_tr = set(train["order_id"])
    ids_va = set(val["order_id"])
    ids_te = set(test["order_id"])
    if (ids_tr & ids_va) or (ids_tr & ids_te) or (ids_va & ids_te):
        raise GrainMismatchError("Overlapping order_id(s) detected across Train/Val/Test splits")

    if train[timestamp_col].max() >= val[timestamp_col].min():
        raise LeakageViolationError(
            "Temporal leakage: train max timestamp >= validation min timestamp"
        )
    if val[timestamp_col].max() >= test[timestamp_col].min():
        raise LeakageViolationError(
            "Temporal leakage: validation max timestamp >= test min timestamp"
        )


def split_mart_chronologically(
    mart_df: pd.DataFrame,
    config: ChronologicalSplitConfig | None = None,
) -> ChronologicalSplits:
    """Partition `mart_orders` into strictly chronological Train / Val / Test DataFrames."""
    cfg = config if config is not None else ChronologicalSplitConfig()

    for col in ("order_id", cfg.timestamp_col):
        if col not in mart_df.columns:
            msg = f"Mart DataFrame missing required column '{col}'"
            raise ContractViolationError(msg)

    if mart_df[cfg.timestamp_col].isna().any():
        msg = f"Null timestamp(s) found in '{cfg.timestamp_col}'"
        raise ContractViolationError(msg)

    dup_count = int(mart_df["order_id"].duplicated().sum())
    if dup_count > 0:
        msg = f"Duplicate order_id(s) detected before splitting: {dup_count}"
        raise GrainMismatchError(msg)

    ts = pd.to_datetime(mart_df[cfg.timestamp_col])
    val_ts = pd.Timestamp(cfg.val_start)
    test_ts = pd.Timestamp(cfg.test_start)

    train = mart_df.loc[ts < val_ts].reset_index(drop=True)
    val = mart_df.loc[(ts >= val_ts) & (ts < test_ts)].reset_index(drop=True)
    test = mart_df.loc[ts >= test_ts].reset_index(drop=True)

    if len(train) + len(val) + len(test) != len(mart_df):
        raise GrainMismatchError("Split row counts do not sum to input mart row count")

    _validate_split_integrity(train=train, val=val, test=test, timestamp_col=cfg.timestamp_col)
    return ChronologicalSplits(train=train, val=val, test=test, config=cfg)


def save_chronological_splits(
    mart_path: Path,
    splits_dir: Path,
    config: ChronologicalSplitConfig | None = None,
) -> dict[str, int]:
    """Read `mart_orders.parquet`, split chronologically, and persist train/val/test Parquets."""
    if not mart_path.is_file():
        msg = f"Mart file not found: {mart_path}"
        raise FileNotFoundError(msg)

    mart_df = pd.read_parquet(mart_path)
    splits = split_mart_chronologically(mart_df=mart_df, config=config)

    splits_dir.mkdir(parents=True, exist_ok=True)
    splits.train.to_parquet(splits_dir / "train.parquet", index=False)
    splits.val.to_parquet(splits_dir / "val.parquet", index=False)
    splits.test.to_parquet(splits_dir / "test.parquet", index=False)

    return {
        SplitName.TRAIN.value: len(splits.train),
        SplitName.VAL.value: len(splits.val),
        SplitName.TEST.value: len(splits.test),
    }


def load_chronological_splits(
    splits_dir: Path,
    config: ChronologicalSplitConfig | None = None,
) -> ChronologicalSplits:
    """Load persisted train/val/test Parquets and re-verify disjointness & temporal ordering."""
    cfg = config if config is not None else ChronologicalSplitConfig()
    paths = {name: splits_dir / f"{name}.parquet" for name in ("train", "val", "test")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        msg = f"Missing split Parquet file(s): {', '.join(missing)}"
        raise FileNotFoundError(msg)

    train = pd.read_parquet(paths["train"])
    val = pd.read_parquet(paths["val"])
    test = pd.read_parquet(paths["test"])
    _validate_split_integrity(train=train, val=val, test=test, timestamp_col=cfg.timestamp_col)
    return ChronologicalSplits(train=train, val=val, test=test, config=cfg)
