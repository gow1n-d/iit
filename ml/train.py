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
        
    df = pd.DataFrame(data, columns=[
        "temperature", "fiber_tension", "motor_current", 
        "vibration_x", "vibration_y", "vibration_z", "label"
    ])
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
    # If the DB introduces new labels, we should gracefully handle or just filter
    # Ensure all labels in y are mapped
    y_encoded = y.map(label_mapping).fillna(0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_acc = rf_model.score(X_test_scaled, y_test)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb_model.fit(X_train_scaled, y_train)
    xgb_acc = xgb_model.score(X_test_scaled, y_test)
    print(f"XGBoost Accuracy: {xgb_acc:.4f}")
    
    print("Saving models and artifacts...")
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    joblib.dump(rf_model, os.path.join(ARTIFACTS_DIR, "rf_model.pkl"))
    joblib.dump(xgb_model, os.path.join(ARTIFACTS_DIR, "xgb_model.pkl"))
    joblib.dump(label_mapping, os.path.join(ARTIFACTS_DIR, "label_mapping.pkl"))
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true", help="Retrain using database data")
    args = parser.parse_args()
    
    train_models(args.retrain)
