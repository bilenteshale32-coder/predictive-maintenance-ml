"""
Configuration for the Predictive Maintenance ML System.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Data preprocessing configuration."""
    data_path: str = "data/sensor_data.csv"
    test_split: float = 0.2
    val_split: float = 0.1
    sequence_length: int = 50
    max_rul: int = 125  # Cap RUL at this value (piece-wise linear)
    sensor_columns: List[str] = field(default_factory=lambda: [
        f"sensor_{i}" for i in range(1, 22)
    ])
    setting_columns: List[str] = field(default_factory=lambda: [
        "setting_1", "setting_2", "setting_3"
    ])
    normalize: bool = True
    remove_constant: bool = True


@dataclass
class LSTMConfig:
    """LSTM model configuration."""
    input_size: int = 24   # Features after engineering
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    num_epochs: int = 50
    patience: int = 10     # Early stopping patience
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5


@dataclass
class XGBConfig:
    """XGBoost classifier configuration."""
    n_estimators: int = 200
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 3
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    num_classes: int = 3   # normal, degraded, critical
    class_boundaries: List[int] = field(
        default_factory=lambda: [50, 15]  # RUL thresholds
    )


@dataclass
class TrainingConfig:
    """Top-level training configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    output_dir: str = "models"
    seed: int = 42
    device: str = "auto"  # "auto" | "cuda" | "cpu"
