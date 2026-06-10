"""
main.py — Step 4: FastAPI Backend for ThreatLens.

Endpoints:
  POST /predict  — Predict threat category for a network connection
  GET  /stats    — Return model performance metrics
  GET  /health   — Health check
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ThreatLens API",
    description="Network intrusion detection API powered by ML",
    version="1.0.0",
)

# Allow Streamlit dashboard to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load model artifacts on startup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# These get loaded once when the server starts
model = None
scaler = None
label_encoders = None
feature_names = None
cat_to_int = None
int_to_cat = None
dropped_features = None
metrics_data = None

# NSL-KDD column order (41 features, same as preprocess.py)
ALL_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


@app.on_event("startup")
def load_artifacts():
    """Load all model artifacts when the API starts."""
    global model, scaler, label_encoders, feature_names
    global cat_to_int, int_to_cat, dropped_features, metrics_data

    try:
        model = joblib.load(os.path.join(MODEL_DIR, "threat_model.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
        cat_to_int = joblib.load(os.path.join(MODEL_DIR, "cat_to_int.pkl"))
        dropped_features = joblib.load(os.path.join(MODEL_DIR, "dropped_features.pkl"))
        int_to_cat = {v: k for k, v in cat_to_int.items()}

        metrics_path = os.path.join(MODEL_DIR, "metrics.json")
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)

        print("[API] All model artifacts loaded successfully")
    except Exception as e:
        print(f"[API ERROR] Failed to load artifacts: {e}")
        print("[API] Run 'python train.py' first to generate model files")


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------
class ConnectionInput(BaseModel):
    """
    Input: raw network connection features.
    Only the 9 key features are required — rest default to 0.
    """
    duration: float = 0
    protocol_type: str = "tcp"
    service: str = "http"
    flag: str = "SF"
    src_bytes: float = 0
    dst_bytes: float = 0
    land: float = 0
    wrong_fragment: float = 0
    urgent: float = 0
    # Optional: allow full 41 features for CSV batch processing
    hot: float = 0
    num_failed_logins: float = 0
    logged_in: float = 0
    num_compromised: float = 0
    root_shell: float = 0
    su_attempted: float = 0
    num_root: float = 0
    num_file_creations: float = 0
    num_shells: float = 0
    num_access_files: float = 0
    num_outbound_cmds: float = 0
    is_host_login: float = 0
    is_guest_login: float = 0
    count: float = 0
    srv_count: float = 0
    serror_rate: float = 0
    srv_serror_rate: float = 0
    rerror_rate: float = 0
    srv_rerror_rate: float = 0
    same_srv_rate: float = 0
    diff_srv_rate: float = 0
    srv_diff_host_rate: float = 0
    dst_host_count: float = 0
    dst_host_srv_count: float = 0
    dst_host_same_srv_rate: float = 0
    dst_host_diff_srv_rate: float = 0
    dst_host_same_src_port_rate: float = 0
    dst_host_srv_diff_host_rate: float = 0
    dst_host_serror_rate: float = 0
    dst_host_srv_serror_rate: float = 0
    dst_host_rerror_rate: float = 0
    dst_host_srv_rerror_rate: float = 0


class PredictionResponse(BaseModel):
    threat_category: str
    confidence: float
    is_threat: bool
    top_risk_factors: list


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------
def prepare_input(data: ConnectionInput) -> np.ndarray:
    """
    Transform raw input into model-ready features:
    1. Build full 41-feature vector
    2. Encode categoricals
    3. Scale with saved scaler
    4. Drop correlated features
    5. Add engineered features
    """
    # Build feature dict from input
    input_dict = {}
    for col in ALL_COLUMNS:
        val = getattr(data, col)
        if col in CATEGORICAL_COLS:
            # Encode categorical using saved LabelEncoder
            le = label_encoders[col]
            try:
                val = le.transform([val])[0]
            except ValueError:
                # Unknown category — use 0 as fallback
                val = 0
        input_dict[col] = float(val)

    # Create array in correct column order
    values = np.array([input_dict[col] for col in ALL_COLUMNS]).reshape(1, -1)

    # Scale using saved scaler
    values_scaled = scaler.transform(values)

    # Drop correlated features (same ones dropped during training)
    remaining_cols = [c for c in ALL_COLUMNS if c not in dropped_features]
    col_indices = [ALL_COLUMNS.index(c) for c in remaining_cols]
    values_filtered = values_scaled[:, col_indices]

    # Add engineered features
    src_idx = remaining_cols.index("src_bytes")
    dst_idx = remaining_cols.index("dst_bytes")
    count_idx = remaining_cols.index("count")
    srv_count_idx = remaining_cols.index("srv_count")
    serror_idx = remaining_cols.index("serror_rate")
    rerror_idx = remaining_cols.index("rerror_rate")

    byte_ratio = values_filtered[0, src_idx] / (values_filtered[0, dst_idx] + 1)
    connection_rate = values_filtered[0, count_idx] / (values_filtered[0, srv_count_idx] + 1)
    error_rate = values_filtered[0, serror_idx] + values_filtered[0, rerror_idx]

    values_final = np.append(values_filtered, [[byte_ratio, connection_rate, error_rate]], axis=1)

    return values_final, input_dict


def get_risk_factors(input_dict, prediction_proba, top_n=3):
    """
    Identify top risk factors — features that deviate most from normal.
    Uses feature importance from the model weighted by feature values.
    """
    if metrics_data and "feature_importance" in metrics_data:
        important_features = [f["feature"] for f in metrics_data["feature_importance"]]
        # Return top N important features that have non-zero values
        risk_factors = []
        for feat in important_features:
            if feat in input_dict and input_dict[feat] != 0:
                risk_factors.append(feat)
            elif feat in ["byte_ratio", "connection_rate", "error_rate"]:
                risk_factors.append(feat)
            if len(risk_factors) >= top_n:
                break
        # If we don't have enough, just take top important features
        while len(risk_factors) < top_n and len(important_features) > len(risk_factors):
            feat = important_features[len(risk_factors)]
            if feat not in risk_factors:
                risk_factors.append(feat)
        return risk_factors[:top_n]
    return ["src_bytes", "dst_bytes", "service"]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(data: ConnectionInput):
    """
    Predict threat category for a single network connection.
    Returns category, confidence score, threat flag, and top risk factors.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    try:
        X, input_dict = prepare_input(data)

        # Get prediction with confidence
        pred_class = model.predict(X)[0]
        pred_proba = model.predict_proba(X)[0]

        category = int_to_cat[pred_class]
        confidence = float(np.max(pred_proba))
        is_threat = category != "Normal"

        risk_factors = get_risk_factors(input_dict, pred_proba)

        return PredictionResponse(
            threat_category=category,
            confidence=round(confidence, 4),
            is_threat=is_threat,
            top_risk_factors=risk_factors,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/stats")
def get_stats():
    """Return model performance metrics from metrics.json."""
    if metrics_data is None:
        raise HTTPException(status_code=503, detail="Metrics not loaded. Run train.py first.")
    return metrics_data


@app.get("/health")
def health_check():
    """Health check — confirms API and model are ready."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model else None,
    }
