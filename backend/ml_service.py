import os
import joblib
import numpy as np
import shap
from typing import Dict, Any, List
from collections import deque

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml", "model_artifacts")

FEATURE_NAMES = ["Temperature", "Tension", "Current", "Vibration X", "Vibration Y", "Vibration Z"]
FEATURE_COLS = ["temperature", "fiber_tension", "motor_current",
                "vibration_x", "vibration_y", "vibration_z"]
WINDOW_SIZE = 10  # Must match ml/train.py

# Load traditional ML artifacts
try:
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    rf_model = joblib.load(os.path.join(ARTIFACTS_DIR, "rf_model.pkl"))
    xgb_model = joblib.load(os.path.join(ARTIFACTS_DIR, "xgb_model.pkl"))
    label_mapping = joblib.load(os.path.join(ARTIFACTS_DIR, "label_mapping.pkl"))
    
    idx_to_label = {v: k for k, v in label_mapping.items()}
    
    # Initialize SHAP explainers for tree models
    xgb_explainer = shap.TreeExplainer(xgb_model)
    rf_explainer = shap.TreeExplainer(rf_model)
    print("Traditional ML models loaded successfully.")
except Exception as e:
    print(f"Failed to load traditional ML artifacts: {e}")
    scaler = None
    rf_model = None
    xgb_model = None
    idx_to_label = {}
    xgb_explainer = None
    rf_explainer = None

# Lazy-loaded PyTorch DL models
_dl_models = {}


def _build_model_from_checkpoint(checkpoint):
    """Reconstruct the correct PyTorch model class from a checkpoint."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    
    model_class = checkpoint['model_class']
    num_features = checkpoint['num_features']
    num_classes = checkpoint['num_classes']
    window_size = checkpoint['window_size']
    
    if model_class == "1d_cnn":
        from ml.train import CNN1D
        model = CNN1D(num_features, num_classes, window_size)
    elif model_class == "lstm":
        from ml.train import LSTMModel
        model = LSTMModel(num_features, num_classes)
    elif model_class == "cnn_lstm":
        from ml.train import CNNLSTM
        model = CNNLSTM(num_features, num_classes, window_size)
    else:
        return None
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def _get_dl_model(model_type: str):
    """Lazily load PyTorch DL models to avoid slow startup."""
    if model_type in _dl_models:
        return _dl_models[model_type]
    
    model_path = os.path.join(ARTIFACTS_DIR, f"{model_type}_model.pt")
    if not os.path.exists(model_path):
        print(f"DL model not found: {model_path}")
        return None
    
    try:
        import torch  # type: ignore
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        model = _build_model_from_checkpoint(checkpoint)
        if model is not None:
            _dl_models[model_type] = model
            print(f"Loaded DL model: {model_type}")
        return model
    except Exception as e:
        print(f"Failed to load DL model {model_type}: {e}")
        return None


# Internal buffers for feature engineering (rolling stats)
HISTORY_WINDOW = 10
temp_history = deque(maxlen=HISTORY_WINDOW)
tension_history = deque(maxlen=HISTORY_WINDOW)
vibration_history = deque(maxlen=HISTORY_WINDOW)
current_history = deque(maxlen=HISTORY_WINDOW)

# Sliding window buffer for DL inference (stores scaled feature vectors)
_dl_window_buffer = deque(maxlen=WINDOW_SIZE)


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


def _predict_traditional(features_scaled: np.ndarray, model_type: str) -> Dict[str, Any]:
    """Predict using XGBoost or Random Forest (single-sample, snapshot)."""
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
    
    # Calculate most influential sensor
    shap_abs = np.abs(class_shap)
    total_shap = np.sum(shap_abs)
    
    shap_dict = {name: float(val) for name, val in zip(FEATURE_NAMES, class_shap)}
    
    most_influential = FEATURE_NAMES[np.argmax(shap_abs)]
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


def _predict_deep_learning(features_scaled: np.ndarray, model_type: str) -> Dict[str, Any]:
    """Predict using a PyTorch DL model (CNN / LSTM / CNN-LSTM) with sliding window."""
    import torch  # type: ignore
    
    # Push current sample into the sliding window buffer
    _dl_window_buffer.append(features_scaled[0])
    
    if len(_dl_window_buffer) < WINDOW_SIZE:
        # Not enough history yet — fall back to XGBoost
        return _predict_traditional(features_scaled, "xgboost")
    
    dl_model = _get_dl_model(model_type)
    if dl_model is None:
        # Model file doesn't exist — fall back to XGBoost
        return _predict_traditional(features_scaled, "xgboost")
    
    # Shape the window: (1, WINDOW_SIZE, num_features)
    window = np.array(list(_dl_window_buffer))
    window_tensor = torch.FloatTensor(window).unsqueeze(0)
    
    with torch.no_grad():
        outputs = dl_model(window_tensor)
        probs = torch.softmax(outputs, dim=1).numpy()[0]
    
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    label = idx_to_label.get(pred_idx, "Unknown")
    
    if label == "Normal":
        print_status = "NORMAL"
    elif confidence > 0.8:
        print_status = "DEFECT"
    else:
        print_status = "WARNING"
    
    # DL models don't produce SHAP values directly — provide feature magnitude-based attribution
    latest_sample = features_scaled[0]
    feature_importance = np.abs(latest_sample)
    total_importance = np.sum(feature_importance)
    
    shap_dict = {name: float(val) for name, val in zip(FEATURE_NAMES, latest_sample)}
    
    most_influential = FEATURE_NAMES[np.argmax(feature_importance)]
    contribution_pct = (np.max(feature_importance) / total_importance * 100) if total_importance > 0 else 0
    
    return {
        "print_status": print_status,
        "defect_label": label,
        "confidence": confidence,
        "shap_values": shap_dict,
        "base_value": 0.0,
        "most_influential_sensor": most_influential,
        "contribution_percentage": float(contribution_pct),
        "model_note": f"Using {model_type.upper()} (window={WINDOW_SIZE})"
    }


def predict_defect(data: Dict[str, float], model_type: str = "xgboost") -> Dict[str, Any]:
    if not xgb_model or not rf_model:
        return {"defect_label": "Unknown", "confidence": 0.0, "shap_values": {},
                "print_status": "UNKNOWN", "base_value": 0.0,
                "most_influential_sensor": "Unknown", "contribution_percentage": 0.0}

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

    # Route to the appropriate model
    if model_type in ("1d_cnn", "lstm", "cnn_lstm"):
        return _predict_deep_learning(features_scaled, model_type)
    else:
        return _predict_traditional(features_scaled, model_type)
