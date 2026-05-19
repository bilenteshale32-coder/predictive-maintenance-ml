# Predictive Maintenance ML System

An end-to-end machine learning system for predicting equipment failures using sensor data. Combines LSTM neural networks for time-series forecasting with XGBoost for classification, served via a Flask REST API.

## Overview

This project addresses industrial predictive maintenance by:

1. **Data Preprocessing** — Clean, normalize, and engineer features from raw sensor readings
2. **Feature Engineering** — Extract statistical, rolling-window, and frequency-domain features
3. **LSTM Model** — Sequence-based deep learning for Remaining Useful Life (RUL) prediction
4. **XGBoost Classifier** — Gradient-boosted trees for failure mode classification
5. **Flask API** — Real-time prediction endpoint for deployment

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Raw Sensor  │────▶│  Preprocessing│────▶│  Feature     │
│  Data (CSV)  │     │  & Cleaning  │     │  Engineering │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                          ┌───────────────────────┼───────────────────────┐
                          │                       │                       │
                   ┌──────▼───────┐     ┌────────▼────────┐    ┌───────▼───────┐
                   │  LSTM Model  │     │  XGBoost Model  │    │  Feature      │
                   │  (RUL Pred.) │     │  (Failure Mode) │    │  Store        │
                   └──────┬───────┘     └────────┬────────┘    └───────────────┘
                          │                       │
                   ┌──────▼───────────────────────▼──────┐
                   │         Flask REST API               │
                   │  /predict/rul   /predict/failure     │
                   └─────────────────────────────────────┘
```

## Project Structure

```
predictive-maintenance-ml/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration
│   ├── data_preprocessing.py  # Data cleaning & normalization
│   ├── feature_engineering.py # Feature extraction
│   ├── lstm_model.py          # LSTM for RUL prediction
│   ├── xgboost_model.py       # XGBoost for failure classification
│   ├── trainer.py             # Training orchestration
│   ├── evaluate.py            # Evaluation metrics & visualization
│   └── utils.py               # Utility functions
├── app/
│   └── main.py                # Flask REST API
├── notebooks/
│   └── exploration.ipynb
├── data/
│   └── README.md
├── models/
│   └── README.md
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
git clone https://github.com/bilenteshale32-coder/predictive-maintenance-ml.git
cd predictive-maintenance-ml
pip install -r requirements.txt
```

## Quick Start

### Train Models

```python
from src.trainer import MaintenanceTrainer
from src.config import TrainingConfig

config = TrainingConfig(
    data_path="data/sensor_data.csv",
    lstm_epochs=50,
    xgb_n_estimators=200,
)

trainer = MaintenanceTrainer(config)
trainer.train_all()
trainer.save_models("models/")
```

### Make Predictions

```python
from src.trainer import MaintenanceTrainer

trainer = MaintenanceTrainer.load("models/")
rul = trainer.predict_rul(sensor_readings)
failure_mode = trainer.predict_failure(sensor_readings)
```

### Run the API

```bash
python -m app.main
# API running at http://localhost:5000
```

```bash
curl -X POST http://localhost:5000/predict/rul \
  -H "Content-Type: application/json" \
  -d '{"sensor_data": [[0.5, 0.3, 0.8, ...]]}'
```

## Dataset

Uses the **NASA C-MAPSS Turbofan Engine Degradation** dataset or compatible sensor data with columns:

| Column | Description |
|--------|-------------|
| unit_id | Equipment identifier |
| cycle | Time cycle |
| setting_1-3 | Operational settings |
| sensor_1-21 | Sensor measurements |

## Key Features

- **Dual-model architecture**: LSTM for time-series RUL + XGBoost for classification
- **Advanced feature engineering**: Rolling statistics, lag features, frequency-domain
- **Early stopping & checkpointing**: Prevent overfitting
- **Comprehensive evaluation**: MSE, MAE, R², confusion matrix, classification report
- **Production-ready API**: Flask REST endpoint with input validation

## Technologies

- Python 3.10+
- PyTorch (LSTM)
- XGBoost
- scikit-learn
- pandas / NumPy
- Flask
- Matplotlib / Seaborn

## License

MIT License
