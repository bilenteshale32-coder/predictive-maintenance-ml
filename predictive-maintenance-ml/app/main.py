"""
Flask REST API for predictive maintenance predictions.
"""

import logging
import numpy as np
from flask import Flask, request, jsonify

from src.trainer import MaintenanceTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load trained models on startup
MODEL_DIR = "models"
trainer = None

try:
    trainer = MaintenanceTrainer.load(MODEL_DIR)
    logger.info("Models loaded from %s", MODEL_DIR)
except Exception as e:
    logger.warning("Could not load models: %s — train first.", e)


@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "running",
        "lstm_loaded": trainer is not None and trainer.lstm_trainer is not None,
        "xgb_loaded": trainer is not None and trainer.xgb_classifier is not None,
    })


@app.route("/predict/rul", methods=["POST"])
def predict_rul():
    """Predict Remaining Useful Life from sensor sequence.

    Expects JSON: {"sensor_data": [[...], [...], ...]}
    where sensor_data is a 3D array (batch, seq_len, features).
    """
    if trainer is None or trainer.lstm_trainer is None:
        return jsonify({"error": "LSTM model not loaded."}), 503

    data = request.get_json()
    if not data or "sensor_data" not in data:
        return jsonify({"error": "Missing 'sensor_data' field."}), 400

    try:
        X = np.array(data["sensor_data"], dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]  # add batch dim
        predictions = trainer.predict_rul(X)
        return jsonify({
            "rul_predictions": predictions.tolist(),
            "unit": "cycles",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/failure", methods=["POST"])
def predict_failure():
    """Predict failure class from feature vector.

    Expects JSON: {"features": [[...], [...]]}
    where features is a 2D array (batch, num_features).
    """
    if trainer is None or trainer.xgb_classifier is None:
        return jsonify({"error": "XGBoost model not loaded."}), 503

    data = request.get_json()
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' field."}), 400

    try:
        X = np.array(data["features"], dtype=np.float32)
        predictions = trainer.predict_failure(X)
        label_map = {0: "Normal", 1: "Degraded", 2: "Critical"}
        labels = [label_map.get(int(p), "Unknown") for p in predictions]
        return jsonify({
            "predictions": predictions.tolist(),
            "labels": labels,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
