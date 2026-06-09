import os
import sys
import pandas as pd
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "ml", "model_artifacts")
DATA_DIR = os.path.join(BASE_DIR, "data")
sys.path.append(BASE_DIR)

if not os.path.exists(ARTIFACTS_DIR):
    os.makedirs(ARTIFACTS_DIR)
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

classes = [
    "Normal", "Fiber Breakage", "Nozzle Clogging", 
    "Poor Layer Adhesion", "Delamination", "Fiber Misalignment"
]

FEATURE_COLS = ["temperature", "fiber_tension", "motor_current",
                "vibration_x", "vibration_y", "vibration_z"]
WINDOW_SIZE = 10  # Sliding window for DL models


def generate_synthetic_data(n_samples=10000):
    np.random.seed(42)
    data = []
    for _ in range(n_samples):
        label = np.random.choice(classes, p=[0.7, 0.05, 0.05, 0.05, 0.05, 0.1])
        temp = 220.0 + np.random.normal(0, 2.0)
        tension = 5.0 + np.random.normal(0, 0.2)
        current = 1.2 + np.random.normal(0, 0.1)
        vib_x = np.random.uniform(0.1, 0.5)
        vib_y = np.random.uniform(0.1, 0.5)
        vib_z = np.random.uniform(0.5, 1.5)
        
        if label == "Fiber Breakage":
            tension = np.random.uniform(0.0, 0.5)
            current = np.random.uniform(0.4, 0.8)
        elif label == "Nozzle Clogging":
            temp = 220.0 + np.random.normal(10, 5.0)
            current = np.random.uniform(2.0, 3.0)
        elif label == "Poor Layer Adhesion":
            temp = 220.0 - np.random.normal(15, 5.0)
        elif label == "Delamination":
            vib_z = np.random.uniform(2.0, 4.0)
        elif label == "Fiber Misalignment":
            tension = np.random.uniform(1.0, 3.0)
            vib_x = np.random.uniform(1.0, 2.5)
            vib_y = np.random.uniform(1.0, 2.5)

        data.append([temp, tension, current, vib_x, vib_y, vib_z, label])
        
    df = pd.DataFrame(data, columns=FEATURE_COLS + ["label"])
    return df


def get_data_from_db():
    from backend.database import engine
    query = "SELECT temperature, fiber_tension, motor_current, vibration_x, vibration_y, vibration_z, defect_label as label FROM sensor_data"
    df = pd.read_sql(query, engine)
    
    # If not enough data, pad with synthetic data to prevent training crashes
    if len(df) < 100:
        print("Not enough data in DB. Merging with synthetic data...")
        df_syn = generate_synthetic_data(1000)
        df = pd.concat([df, df_syn], ignore_index=True)
    return df


def create_sliding_windows(X, y, window_size):
    """Create sliding windows from flat features for sequence models."""
    X_windows = []
    y_windows = []
    for i in range(len(X) - window_size + 1):
        X_windows.append(X[i:i + window_size])
        y_windows.append(y[i + window_size - 1])  # Label is from the last timestep
    return np.array(X_windows), np.array(y_windows)


# ===========================
# PyTorch Model Definitions
# ===========================
import torch  # type: ignore
import torch.nn as nn  # type: ignore


class CNN1D(nn.Module):
    """1D Convolutional Neural Network — good for detecting sudden spikes/patterns."""
    def __init__(self, num_features, num_classes, window_size):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x: (batch, window_size, num_features) -> transpose to (batch, num_features, window_size)
        x = x.transpose(1, 2)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class LSTMModel(nn.Module):
    """LSTM — good for tracking long-term temporal trends."""
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.lstm1 = nn.LSTM(num_features, 64, batch_first=True, num_layers=1)
        self.dropout1 = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True, num_layers=1)
        self.dropout2 = nn.Dropout(0.2)
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x[:, -1, :])  # Take last timestep
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class CNNLSTM(nn.Module):
    """CNN-LSTM Hybrid — recommended approach for time-series defect detection."""
    def __init__(self, num_features, num_classes, window_size):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x: (batch, window_size, num_features) -> (batch, num_features, window_size)
        x = x.transpose(1, 2)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        # Back to (batch, seq_len, channels) for LSTM
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = self.dropout(x[:, -1, :])
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def train_pytorch_model(model, X_train, y_train, X_val, y_val, epochs=30, lr=0.001):
    """Train a PyTorch model and return validation accuracy."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.LongTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.LongTensor(y_val).to(device)
    
    # Training
    batch_size = 64
    n_batches = len(X_train_t) // batch_size
    
    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        
        for i in range(n_batches):
            batch_idx = indices[i * batch_size : (i + 1) * batch_size]
            X_batch = X_train_t[batch_idx]
            y_batch = y_train_t[batch_idx]
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    
    # Evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(X_val_t)
        _, predicted = torch.max(outputs, 1)
        accuracy = (predicted == y_val_t).float().mean().item()
    
    return accuracy, model.cpu()


def train_models(retrain_from_db=False):
    if retrain_from_db:
        print("Fetching data from SQLite database for retraining...")
        df = get_data_from_db()
    else:
        print("Generating synthetic dataset...")
        df = generate_synthetic_data()
        df.to_csv(os.path.join(DATA_DIR, "synthetic_dataset.csv"), index=False)
    
    X = df.drop("label", axis=1)
    y = df["label"]
    
    label_mapping = {cls: idx for idx, cls in enumerate(classes)}
    y_encoded = y.map(label_mapping).fillna(0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # =====================================================
    # Traditional ML Models (snapshot-based, single sample)
    # =====================================================
    print("\n" + "="*60)
    print("TRAINING TRADITIONAL ML MODELS")
    print("="*60)
    
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_acc = rf_model.score(X_test_scaled, y_test)
    print(f"  Random Forest Accuracy: {rf_acc:.4f}")
    
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb_model.fit(X_train_scaled, y_train)
    xgb_acc = xgb_model.score(X_test_scaled, y_test)
    print(f"  XGBoost Accuracy: {xgb_acc:.4f}")
    
    # Save traditional models
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    joblib.dump(rf_model, os.path.join(ARTIFACTS_DIR, "rf_model.pkl"))
    joblib.dump(xgb_model, os.path.join(ARTIFACTS_DIR, "xgb_model.pkl"))
    joblib.dump(label_mapping, os.path.join(ARTIFACTS_DIR, "label_mapping.pkl"))
    
    # =====================================================
    # Deep Learning Models (window-based, sequence input)
    # =====================================================
    print("\n" + "="*60)
    print("TRAINING DEEP LEARNING MODELS (PyTorch)")
    print("="*60)

    num_classes = len(classes)
    num_features = len(FEATURE_COLS)
    
    # Scale ALL data with the same scaler for window creation
    X_all_scaled = scaler.transform(X.values)
    y_all_encoded = y_encoded.values
    
    X_windows, y_windows = create_sliding_windows(X_all_scaled, y_all_encoded, WINDOW_SIZE)
    
    # Split windows
    X_w_train, X_w_test, y_w_train, y_w_test = train_test_split(
        X_windows, y_windows, test_size=0.2, random_state=42
    )
    
    dl_models = {
        "1d_cnn": CNN1D(num_features, num_classes, WINDOW_SIZE),
        "lstm": LSTMModel(num_features, num_classes),
        "cnn_lstm": CNNLSTM(num_features, num_classes, WINDOW_SIZE),
    }
    
    for name, model in dl_models.items():
        print(f"\nTraining {name.upper()}...")
        acc, trained_model = train_pytorch_model(
            model, X_w_train, y_w_train, X_w_test, y_w_test,
            epochs=30, lr=0.001
        )
        print(f"  {name.upper()} Accuracy: {acc:.4f}")
        
        save_path = os.path.join(ARTIFACTS_DIR, f"{name}_model.pt")
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'model_class': name,
            'num_features': num_features,
            'num_classes': num_classes,
            'window_size': WINDOW_SIZE,
        }, save_path)
        print(f"  Saved to {save_path}")
    
    print("\n" + "="*60)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Retrain using database data")
    args = parser.parse_args()
    
    train_models(args.retrain)
