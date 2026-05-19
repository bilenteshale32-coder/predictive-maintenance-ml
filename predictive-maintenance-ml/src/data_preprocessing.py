"""
Data preprocessing for sensor data: loading, cleaning, normalization, RUL labeling.
"""

import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .config import DataConfig

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Load and preprocess raw sensor data for predictive maintenance."""

    def __init__(self, config: DataConfig):
        self.config = config
        self.scaler = MinMaxScaler()
        self._feature_columns: list = []

    # ── loading ──────────────────────────────────────────────────────────

    def load_cmapss(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load NASA C-MAPSS format (space-separated, no header)."""
        path = path or self.config.data_path

        columns = ["unit_id", "cycle"] + self.config.setting_columns + self.config.sensor_columns
        df = pd.read_csv(path, sep=r"\s+", header=None, names=columns)

        logger.info(
            "Loaded %d rows, %d units from %s",
            len(df), df["unit_id"].nunique(), path,
        )
        return df

    def load_csv(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load a standard CSV with headers."""
        path = path or self.config.data_path
        df = pd.read_csv(path)
        logger.info("Loaded %d rows from %s", len(df), path)
        return df

    # ── RUL labeling ─────────────────────────────────────────────────────

    def add_rul_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Remaining Useful Life column (piece-wise linear capped)."""
        max_cycles = df.groupby("unit_id")["cycle"].max().reset_index()
        max_cycles.columns = ["unit_id", "max_cycle"]
        df = df.merge(max_cycles, on="unit_id")
        df["rul"] = df["max_cycle"] - df["cycle"]
        df["rul"] = df["rul"].clip(upper=self.config.max_rul)
        df.drop(columns=["max_cycle"], inplace=True)
        logger.info("RUL labels added (capped at %d).", self.config.max_rul)
        return df

    def add_failure_labels(
        self, df: pd.DataFrame, boundaries: Optional[list] = None
    ) -> pd.DataFrame:
        """Categorize RUL into failure classes: normal / degraded / critical."""
        boundaries = boundaries or [50, 15]
        high, low = sorted(boundaries, reverse=True)

        def _classify(rul):
            if rul > high:
                return 0  # normal
            elif rul > low:
                return 1  # degraded
            else:
                return 2  # critical

        df["failure_class"] = df["rul"].apply(_classify)
        counts = df["failure_class"].value_counts().to_dict()
        logger.info("Failure classes: %s", counts)
        return df

    # ── cleaning ─────────────────────────────────────────────────────────

    def remove_constant_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns with zero variance."""
        numeric = df.select_dtypes(include=[np.number])
        constant_cols = [c for c in numeric.columns if numeric[c].std() == 0]
        if constant_cols:
            df = df.drop(columns=constant_cols)
            logger.info("Removed %d constant columns: %s", len(constant_cols), constant_cols)
        return df

    # ── normalization ────────────────────────────────────────────────────

    def normalize(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Min-max normalize sensor and setting columns."""
        feature_cols = [
            c for c in df.columns
            if c not in ("unit_id", "cycle", "rul", "failure_class")
        ]
        self._feature_columns = feature_cols

        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        else:
            df[feature_cols] = self.scaler.transform(df[feature_cols])

        logger.info("Normalized %d feature columns.", len(feature_cols))
        return df

    # ── sequencing for LSTM ──────────────────────────────────────────────

    def create_sequences(
        self, df: pd.DataFrame, target_col: str = "rul"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sliding-window sequences for LSTM input."""
        seq_len = self.config.sequence_length
        feature_cols = [
            c for c in df.columns
            if c not in ("unit_id", "cycle", "rul", "failure_class")
        ]

        X_list, y_list = [], []
        for uid in df["unit_id"].unique():
            unit_df = df[df["unit_id"] == uid].sort_values("cycle")
            values = unit_df[feature_cols].values
            targets = unit_df[target_col].values

            for i in range(len(values) - seq_len):
                X_list.append(values[i : i + seq_len])
                y_list.append(targets[i + seq_len])

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        logger.info("Created %d sequences of length %d.", len(X), seq_len)
        return X, y

    # ── full pipeline ────────────────────────────────────────────────────

    def run(self, path: Optional[str] = None) -> pd.DataFrame:
        """Execute the full preprocessing pipeline."""
        df = self.load_cmapss(path)
        df = self.add_rul_labels(df)
        df = self.add_failure_labels(df)
        if self.config.remove_constant:
            df = self.remove_constant_columns(df)
        if self.config.normalize:
            df = self.normalize(df)
        return df

    @property
    def feature_columns(self) -> list:
        return self._feature_columns
