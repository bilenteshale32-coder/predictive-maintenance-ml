"""
Evaluation metrics and visualization for predictive maintenance models.
"""

import logging
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    classification_report,
    confusion_matrix,
)

logger = logging.getLogger(__name__)


def evaluate_rul(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Evaluate RUL regression predictions."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # Asymmetric scoring: late predictions are costlier than early
    errors = y_pred - y_true
    late_penalty = np.sum(np.exp(errors[errors > 0] / 13.0) - 1)
    early_penalty = np.sum(np.exp(-errors[errors <= 0] / 10.0) - 1)
    s_score = late_penalty + early_penalty

    results = {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "s_score": float(s_score),
    }

    logger.info(
        "RUL Evaluation — RMSE: %.2f, MAE: %.2f, R²: %.4f, S-score: %.1f",
        rmse, mae, r2, s_score,
    )
    return results


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None,
) -> Dict:
    """Evaluate failure classification predictions."""
    class_names = class_names or ["Normal", "Degraded", "Critical"]
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred)

    logger.info(
        "\n%s", classification_report(y_true, y_pred, target_names=class_names)
    )

    return {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
    }


def print_evaluation_summary(rul_metrics: Dict, cls_metrics: Dict):
    """Pretty-print a combined evaluation summary."""
    print("\n" + "=" * 60)
    print("  PREDICTIVE MAINTENANCE — EVALUATION SUMMARY")
    print("=" * 60)

    print("\n  RUL Regression (LSTM):")
    print(f"    RMSE:       {rul_metrics['rmse']:.2f} cycles")
    print(f"    MAE:        {rul_metrics['mae']:.2f} cycles")
    print(f"    R²:         {rul_metrics['r2']:.4f}")
    print(f"    S-score:    {rul_metrics['s_score']:.1f}")

    print("\n  Failure Classification (XGBoost):")
    print(f"    Accuracy:   {cls_metrics['accuracy']:.1%}")
    print(f"    Macro F1:   {cls_metrics['macro_f1']:.4f}")

    print("\n  Confusion Matrix:")
    cm = cls_metrics["confusion_matrix"]
    labels = ["Normal", "Degraded", "Critical"]
    header = "            " + "  ".join(f"{l:>10}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        print(f"    {labels[i]:>10}" + "  ".join(f"{v:>10}" for v in row))

    print("\n" + "=" * 60)
