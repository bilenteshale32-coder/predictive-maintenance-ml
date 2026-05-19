"""
Feature engineering: rolling statistics, lag features, and derived signals.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Extract engineered features from raw sensor data."""

    def __init__(
        self,
        sensor_columns: List[str],
        window_sizes: Optional[List[int]] = None,
        lag_steps: Optional[List[int]] = None,
    ):
        self.sensor_columns = sensor_columns
        self.window_sizes = window_sizes or [5, 10, 20]
        self.lag_steps = lag_steps or [1, 5, 10]

    # ── rolling statistics ───────────────────────────────────────────────

    def add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling mean, std, min, max for each sensor per unit."""
        new_cols = {}
        for col in self.sensor_columns:
            if col not in df.columns:
                continue
            for w in self.window_sizes:
                grouped = df.groupby("unit_id")[col]
                rolling = grouped.transform(lambda x: x.rolling(w, min_periods=1).mean())
                new_cols[f"{col}_rmean_{w}"] = rolling

                rolling_std = grouped.transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
                new_cols[f"{col}_rstd_{w}"] = rolling_std

        new_df = pd.DataFrame(new_cols, index=df.index)
        df = pd.concat([df, new_df], axis=1)
        logger.info("Added %d rolling features.", len(new_cols))
        return df

    # ── lag features ─────────────────────────────────────────────────────

    def add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged values and differences."""
        new_cols = {}
        for col in self.sensor_columns:
            if col not in df.columns:
                continue
            for lag in self.lag_steps:
                shifted = df.groupby("unit_id")[col].shift(lag)
                new_cols[f"{col}_lag_{lag}"] = shifted
                new_cols[f"{col}_diff_{lag}"] = df[col] - shifted

        new_df = pd.DataFrame(new_cols, index=df.index)
        df = pd.concat([df, new_df], axis=1)
        df.fillna(0, inplace=True)
        logger.info("Added %d lag/diff features.", len(new_cols))
        return df

    # ── interaction features ─────────────────────────────────────────────

    def add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add cross-sensor interaction terms."""
        new_cols = {}
        cols_in_df = [c for c in self.sensor_columns if c in df.columns]
        for i in range(min(len(cols_in_df), 5)):
            for j in range(i + 1, min(len(cols_in_df), 5)):
                c1, c2 = cols_in_df[i], cols_in_df[j]
                new_cols[f"{c1}_x_{c2}"] = df[c1] * df[c2]

        if new_cols:
            new_df = pd.DataFrame(new_cols, index=df.index)
            df = pd.concat([df, new_df], axis=1)
            logger.info("Added %d interaction features.", len(new_cols))
        return df

    # ── cycle-based features ─────────────────────────────────────────────

    def add_cycle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add normalized cycle position and rate-of-change proxy."""
        max_cycles = df.groupby("unit_id")["cycle"].transform("max")
        df["cycle_norm"] = df["cycle"] / max_cycles
        df["cycle_squared"] = df["cycle_norm"] ** 2
        logger.info("Added cycle-based features.")
        return df

    # ── full pipeline ────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering steps."""
        df = self.add_rolling_features(df)
        df = self.add_lag_features(df)
        df = self.add_interaction_features(df)
        df = self.add_cycle_features(df)
        logger.info("Feature engineering complete — %d total columns.", len(df.columns))
        return df
