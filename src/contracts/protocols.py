"""Structural protocols and typed containers for pluggable feature builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd


@dataclass(frozen=True, slots=True)
class StagingTables:
    """In-memory bundle of cleaned staging tables."""

    geolocation: pd.DataFrame
    category_translation: pd.DataFrame
    customers: pd.DataFrame
    sellers: pd.DataFrame
    products: pd.DataFrame
    orders: pd.DataFrame
    order_items: pd.DataFrame
    order_payments: pd.DataFrame
    order_reviews: pd.DataFrame


@runtime_checkable
class FeatureBuilder(Protocol):
    """Open/Closed interface for modular order-grain feature builders."""

    @property
    def name(self) -> str:
        """Unique builder identifier."""
        ...

    def build(self, spine: pd.DataFrame, tables: StagingTables) -> pd.DataFrame:
        """Return a DataFrame keyed uniquely by `order_id` with engineered columns."""
        ...
