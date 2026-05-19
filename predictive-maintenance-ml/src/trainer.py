"""
Training orchestration — run the full training pipeline.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.model_selection import train_test_split

from .config import TrainingConfig
from .data_preprocessing import DataPreprocessor
from .feature_engineering import FeatureEngineer
from .lstm_model import LSTMTrainer
from .xgboost_model import FailureClassifier
from .utils import set_seed, get_device

logger = logging.getLogger(__name__)


class MaintenanceTrainer:
    """Orchestrate preprocessing, feature engineering, and model training."""

    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()
        set_seed(self.config.seed)
        self.device = get_device(self.config.device)

        self.preprocessor = DataPreprocessor(self.config.data)
        self.feature_engineer = FeatureEngineer(
            sensor_columns=self.config.data.sensor_columns
        )
        self.lstm_trainer: Optional[LSTMTrainer] = None
        self.xgb_classifier: Optional[FailureClassifier] = None

    # ── data preparation ─────────────────────────────────────────────────

    def prepare_data(self, path: Optional[str] = None):
        """Run preprocessing and feature engineering, return splits."""
        df = self.preprocessor.run(path)
        df = self.feature_engineer.run(df)

        # Features for XGBoost (last cycle per unit or all rows)
        feature_cols = [
            c for c in df.columns
            if c not in ("unit_id", "cycle", "rul", "failure_class")
        ]

        X_flat = df[feature_cols].values
        y_rul = df["rul"].values
        y_cls = df["failure_class"].values

        # Train / val / test split
        X_train, X_test, y_rul_train, y_rul_test, y_cls_train, y_cls_test = (
            train_test_split(
                X_flat, y_rul, y_cls,
                test_size=self.config.data.test_split,
                random_state=self.config.seed,
            )
        )
        X_train, X_val, y_rul_train, y_rul_val, y_cls_train, y_cls_val = (
            train_test_split(
                X_train, y_rul_train, y_cls_train,
                test_size=self.config.data.val_split,
                random_state=self.config.seed,
            )
        )

        # Sequences for LSTM
        X_seq, y_seq = self.preprocessor.create_sequences(df, "rul")
        n_train = int(len(X_seq) * (1 - self.config.data.test_split))
        n_val = int(n_train * self.config.data.val_split)
        X_seq_train, X_seq_val, X_seq_test = (
            X_seq[: n_train - n_val],
            X_seq[n_train - n_val : n_train],
            X_seq[n_train:],
        )
        y_seq_train, y_seq_val, y_seq_test = (
            y_seq[: n_train - n_val],
            y_seq[n_train - n_val : n_train],
            y_seq[n_train:],
        )

        return {
            "xgb": {
                "X_train": X_train, "X_val": X_val, "X_test": X_test,
                "y_cls_train": y_cls_train, "y_cls_val": y_cls_val, "y_cls_test": y_cls_test,
                "feature_names": feature_cols,
            },
            "lstm": {
                "X_train": X_seq_train, "X_val": X_seq_val, "X_test": X_seq_test,
                "y_train": y_seq_train, "y_val": y_seq_val, "y_test": y_seq_test,
            },
        }

    # ── training ─────────────────────────────────────────────────────────

    def train_all(self, path: Optional[str] = None):
        """Train both LSTM and XGBoost models."""
        data = self.prepare_data(path)

        # Update LSTM input size based on actual features
        self.config.lstm.input_size = data["lstm"]["X_train"].shape[2]

        # LSTM
        logger.info("Training LSTM model …")
        self.lstm_trainer = LSTMTrainer(self.config.lstm, device=str(self.device))
        lstm_history = self.lstm_trainer.train(
            data["lstm"]["X_train"],
            data["lstm"]["y_train"],
            data["lstm"]["X_val"],
            data["lstm"]["y_val"],
        )

        # XGBoost
        logger.info("Training XGBoost classifier …")
        self.xgb_classifier = FailureClassifier(self.config.xgb)
        self.xgb_classifier.train(
            data["xgb"]["X_train"],
            data["xgb"]["y_cls_train"],
            data["xgb"]["X_val"],
            data["xgb"]["y_cls_val"],
            feature_names=data["xgb"]["feature_names"],
        )

        logger.info("All models trained successfully.")
        return {"lstm_history": lstm_history, "data": data}

    # ── prediction ───────────────────────────────────────────────────────

    def predict_rul(self, X_sequence: np.ndarray) -> np.ndarray:
        """Predict RUL from a sensor sequence."""
        if self.lstm_trainer is None:
            raise RuntimeError("LSTM model not trained or loaded.")
        return self.lstm_trainer.predict(X_sequence)

    def predict_failure(self, X_features: np.ndarray) -> np.ndarray:
        """Predict failure class from feature vector."""
        if self.xgb_classifier is None:
            raise RuntimeError("XGBoost model not trained or loaded.")
        return self.xgb_classifier.predict(X_features)

    # ── persistence ──────────────────────────────────────────────────────

    def save_models(self, output_dir: Optional[str] = None):
        out = Path(output_dir or self.config.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.lstm_trainer:
            self.lstm_trainer.save(str(out / "lstm_rul.pt"))
        if self.xgb_classifier:
            self.xgb_classifier.save(str(out / "xgb_failure.pkl"))

    @classmethod
    def load(cls, model_dir: str, config: Optional[TrainingConfig] = None) -> "MaintenanceTrainer":
        obj = cls(config)
        p = Path(model_dir)
        if (p / "lstm_rul.pt").exists():
            obj.lstm_trainer = LSTMTrainer.load(str(p / "lstm_rul.pt"))
        if (p / "xgb_failure.pkl").exists():
            obj.xgb_classifier = FailureClassifier.load(str(p / "xgb_failure.pkl"))
        return obj
