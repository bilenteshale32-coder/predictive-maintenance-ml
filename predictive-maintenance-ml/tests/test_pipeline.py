"""Unit tests for the Predictive Maintenance ML System."""

import pytest
import numpy as np
import pandas as pd

from src.config import TrainingConfig, DataConfig, LSTMConfig, XGBConfig
from src.feature_engineering import FeatureEngineer
from src.lstm_model import LSTMPredictor, LSTMConfig as LC


class TestConfig:
    def test_defaults(self):
        cfg = TrainingConfig()
        assert cfg.data.max_rul == 125
        assert cfg.lstm.hidden_size == 128
        assert cfg.xgb.n_estimators == 200

    def test_custom(self):
        cfg = TrainingConfig(seed=123)
        assert cfg.seed == 123


class TestFeatureEngineering:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        return pd.DataFrame({
            "unit_id": [1] * 50 + [2] * 50,
            "cycle": list(range(1, 51)) * 2,
            "sensor_1": np.random.randn(100),
            "sensor_2": np.random.randn(100),
            "rul": list(range(49, -1, -1)) * 2,
        })

    def test_rolling_features(self, sample_df):
        fe = FeatureEngineer(sensor_columns=["sensor_1", "sensor_2"], window_sizes=[5])
        result = fe.add_rolling_features(sample_df)
        assert "sensor_1_rmean_5" in result.columns
        assert "sensor_1_rstd_5" in result.columns

    def test_lag_features(self, sample_df):
        fe = FeatureEngineer(sensor_columns=["sensor_1"], lag_steps=[1])
        result = fe.add_lag_features(sample_df)
        assert "sensor_1_lag_1" in result.columns
        assert "sensor_1_diff_1" in result.columns

    def test_cycle_features(self, sample_df):
        fe = FeatureEngineer(sensor_columns=["sensor_1"])
        result = fe.add_cycle_features(sample_df)
        assert "cycle_norm" in result.columns
        assert result["cycle_norm"].max() <= 1.0


class TestLSTMModel:
    def test_forward_pass(self):
        config = LC(input_size=10, hidden_size=32, num_layers=1, bidirectional=False)
        model = LSTMPredictor(config)
        x = np.random.randn(4, 20, 10).astype(np.float32)
        import torch
        out = model(torch.tensor(x))
        assert out.shape == (4,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
