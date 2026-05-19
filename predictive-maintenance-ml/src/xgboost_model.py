"""
XGBoost model for equipment failure mode classification.
"""

import logging
import pickle
from typing import Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

from .config import XGBConfig

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "Normal", 1: "Degraded", 2: "Critical"}


class FailureClassifier:
    """XGBoost-based failure mode classifier."""

    def __init__(self, config: XGBConfig):
        self.config = config
        self.model = XGBClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            learning_rate=config.learning_rate,
            subsample=config.subsample,
            colsample_bytree=config.colsample_bytree,
            min_child_weight=config.min_child_weight,
            reg_alpha=config.reg_alpha,
            reg_lambda=config.reg_lambda,
            num_class=config.num_classes,
            objective="multi:softprob",
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )
        self.feature_names: Optional[list] = None

    # ── training ─────────────────────────────────────────────────────────

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        feature_names: Optional[list] = None,
    ):
        """Fit the XGBoost classifier."""
        self.feature_names = feature_names
        eval_set = [(X_train, y_train)]
        if X_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=False,
        )
        logger.info("XGBoost training complete — %d trees.", self.config.n_estimators)

    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> dict:
        """Run k-fold cross-validation."""
        scores = cross_val_score(self.model, X, y, cv=cv, scoring="f1_macro")
        result = {
            "mean_f1": float(scores.mean()),
            "std_f1": float(scores.std()),
            "fold_scores": scores.tolist(),
        }
        logger.info("CV F1 macro: %.4f ± %.4f", result["mean_f1"], result["std_f1"])
        return result

    # ── prediction ───────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    # ── evaluation ───────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Produce classification report and confusion matrix."""
        y_pred = self.predict(X_test)
        report = classification_report(
            y_test, y_pred,
            target_names=list(LABEL_MAP.values()),
            output_dict=True,
        )
        cm = confusion_matrix(y_test, y_pred)
        logger.info("\n%s", classification_report(
            y_test, y_pred, target_names=list(LABEL_MAP.values())
        ))
        return {"classification_report": report, "confusion_matrix": cm.tolist()}

    # ── feature importance ───────────────────────────────────────────────

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Return top-n important features."""
        importance = self.model.feature_importances_
        names = self.feature_names or [f"f_{i}" for i in range(len(importance))]
        df = pd.DataFrame({"feature": names, "importance": importance})
        return df.sort_values("importance", ascending=False).head(top_n)

    # ── persistence ──────────────────────────────────────────────────────

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "config": self.config, "features": self.feature_names}, f)
        logger.info("XGBoost model saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "FailureClassifier":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(data["config"])
        obj.model = data["model"]
        obj.feature_names = data["features"]
        return obj
