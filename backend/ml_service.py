import os
import joblib
import numpy as np
import shap
from typing import Dict, Any, List
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml", "model_artifacts")

# Load artifacts
try:
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    rf_model = joblib.load(os.path.join(ARTIFACTS_DIR, "rf_model.pkl"))
    xgb_model = joblib.load(os.path.join(ARTIFACTS_DIR, "xgb_model.pkl"))
    label_mapping = joblib.load(os.path.join(ARTIFACTS_DIR, "label_mapping.pkl"))
    
    idx_to_label = {v: k for k, v in label_mapping.items()}
    
    # Initialize SHAP explainer for XGBoost
    xgb_explainer = shap.TreeExplainer(xgb_model)
    rf_explainer = shap.TreeExplainer(rf_model)
    print("ML Models loaded successfully.")
except Exception as e:
    print(f"Failed to load ML artifacts: {e}")
    scaler = None
    rf_model = None
    xgb_model = None
    idx_to_label = {}
    xgb_explainer = None
    rf_explainer = None

# Internal buffers for feature engineering
HISTORY_WINDOW = 10
temp_history = deque(maxlen=HISTORY_WINDOW)
tension_history = deque(maxlen=HISTORY_WINDOW)
vibration_history = deque(maxlen=HISTORY_WINDOW)
current_history = deque(maxlen=HISTORY_WINDOW)

def extract_engineered_features(data: Dict[str, float]) -> Dict[str, float]:
    temp_history.append(data["temperature"])
    tension_history.append(data["fiber_tension"])
    vibration_history.append(max(data["vibration_x"], data["vibration_y"], data["vibration_z"]))
    current_history.append(data["motor_current"])
    
    features = {}
    
    if len(temp_history) > 1:
        features["temp_rolling_mean_10s"] = np.mean(temp_history)
        features["tension_variance_10s"] = np.var(tension_history)
        features["vibration_rms"] = np.sqrt(np.mean(np.square(vibration_history)))
        features["current_rate_of_change"] = current_history[-1] - current_history[-2]
        
        # Simple FFT approximation (just the max magnitude ignoring DC)
        fft_vals = np.abs(np.fft.fft(vibration_history))
        features["fft_peak_freq"] = float(np.max(fft_vals[1:])) if len(fft_vals) > 1 else 0.0
    else:
        features["temp_rolling_mean_10s"] = data["temperature"]
        features["tension_variance_10s"] = 0.0
        features["vibration_rms"] = data["vibration_x"]
        features["current_rate_of_change"] = 0.0
        features["fft_peak_freq"] = 0.0
        
    return features

def predict_defect(data: Dict[str, float], model_type: str = "xgboost") -> Dict[str, Any]:
    if not xgb_model or not rf_model:
        return {"defect_label": "Unknown", "confidence": 0.0, "shap_values": {}}

    features_raw = [
        data["temperature"],
        data["fiber_tension"],
        data["motor_current"],
        data["vibration_x"],
        data["vibration_y"],
        data["vibration_z"]
    ]
    features_np = np.array([features_raw])

    # Scale
    features_scaled = scaler.transform(features_np)

    # Predict
    model = rf_model if model_type == "random_forest" else xgb_model
    explainer = rf_explainer if model_type == "random_forest" else xgb_explainer

    probs = model.predict_proba(features_scaled)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    label = idx_to_label.get(pred_idx, "Unknown")

    # Determine Print Status
    if label == "Normal":
        print_status = "NORMAL"
    elif confidence > 0.8:
        print_status = "DEFECT"
    else:
        print_status = "WARNING"

    # Compute SHAP
    shap_vals = explainer.shap_values(features_scaled)
    expected_value = explainer.expected_value
    
    if isinstance(shap_vals, list):
        class_shap = shap_vals[pred_idx][0]
        base_val = expected_value[pred_idx] if isinstance(expected_value, (list, np.ndarray)) else expected_value
    elif len(shap_vals.shape) == 3:
        class_shap = shap_vals[0][:, pred_idx]
        base_val = expected_value[pred_idx] if isinstance(expected_value, (list, np.ndarray)) else expected_value
    else:
        class_shap = shap_vals[0]
        base_val = expected_value
    
    feature_names = ["Temperature", "Tension", "Current", "Vibration X", "Vibration Y", "Vibration Z"]
    
    # Calculate most influential sensor
    shap_abs = np.abs(class_shap)
    total_shap = np.sum(shap_abs)
    
    shap_dict = {name: float(val) for name, val in zip(feature_names, class_shap)}
    
    most_influential = feature_names[np.argmax(shap_abs)]
    contribution_pct = (np.max(shap_abs) / total_shap * 100) if total_shap > 0 else 0
    
    return {
        "print_status": print_status,
        "defect_label": label,
        "confidence": confidence,
        "shap_values": shap_dict,
        "base_value": float(base_val),
        "most_influential_sensor": most_influential,
        "contribution_percentage": float(contribution_pct)
    }
