"""
LSTM model for Remaining Useful Life (RUL) prediction.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import LSTMConfig

logger = logging.getLogger(__name__)


class LSTMPredictor(nn.Module):
    """Bidirectional LSTM for time-series RUL regression."""

    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.config = config

        self.lstm = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=config.bidirectional,
        )

        lstm_output_size = config.hidden_size * (2 if config.bidirectional else 1)

        self.attention = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Attention over time steps
        attn_weights = self.attention(lstm_out)          # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = torch.sum(lstm_out * attn_weights, dim=1)  # (batch, hidden*2)

        output = self.regressor(context).squeeze(-1)     # (batch,)
        return output


class LSTMTrainer:
    """Training loop with early stopping and LR scheduling."""

    def __init__(self, config: LSTMConfig, device: Optional[str] = None):
        self.config = config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = LSTMPredictor(config).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _make_loader(self, X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict:
        """Train the LSTM model."""
        train_loader = self._make_loader(X_train, y_train, shuffle=True)
        val_loader = self._make_loader(X_val, y_val, shuffle=False)
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.config.num_epochs + 1):
            # ── training ──
            self.model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_loss += loss.item() * len(y_batch)
            train_loss = epoch_loss / len(train_loader.dataset)

            # ── validation ──
            val_loss = self._evaluate(val_loader)
            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "Epoch %3d/%d — train: %.4f, val: %.4f",
                    epoch, self.config.num_epochs, train_loss, val_loss,
                )

            # ── early stopping ──
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._best_state = self.model.state_dict().copy()
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.patience:
                    logger.info("Early stopping at epoch %d.", epoch)
                    break

        # Restore best weights
        if hasattr(self, "_best_state"):
            self.model.load_state_dict(self._best_state)

        return history

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            preds = self.model(X_batch)
            total_loss += self.criterion(preds, y_batch).item() * len(y_batch)
        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        preds = self.model(tensor).cpu().numpy()
        return preds

    def save(self, path: str):
        torch.save({
            "model_state": self.model.state_dict(),
            "config": self.config,
        }, path)
        logger.info("LSTM model saved to %s", path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LSTMTrainer":
        checkpoint = torch.load(path, map_location="cpu")
        trainer = cls(checkpoint["config"], device=device)
        trainer.model.load_state_dict(checkpoint["model_state"])
        return trainer
