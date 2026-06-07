# Continuous Carbon Fiber 3D Printing Defect Detection Dashboard

This project is a complete real-time AI dashboard for in-situ defect detection in continuous carbon fiber 3D printing. It uses sensors to gather data, a FastAPI backend to process requests, an XGBoost ML model to detect defects, SHAP for explainable AI, and Streamlit for an industrial dashboard.

## Folder Structure
- `hardware/`: Contains scripts that run on the Raspberry Pi. `sensor_node.py` logs data to SQLite and CSV. `mock_sensors.py` is included for testing without physical hardware.
- `backend/`: FastAPI application, SQLite database schemas, and the ML inference service.
- `frontend/`: Streamlit dashboard application.
- `ml/`: Scripts to generate synthetic datasets and train XGBoost/Random Forest models. Contains `model_artifacts/` where trained `.pkl` models are saved.
- `data/`: CSV log files and the SQLite database are stored here.

## Requirements
To install all dependencies:
```bash
pip install -r requirements.txt
```

## Setup & Running Locally (Windows/Testing)

### 1. Train the ML Model
First, generate the synthetic dataset and train the models:
```bash
python ml/train.py
```
This will create `synthetic_dataset.csv` in `data/` and `.pkl` files in `ml/model_artifacts/`.

### 2. Start the Sensor Node
In a new terminal, start the data acquisition script. It will generate mock sensor data and write to the database:
```bash
python hardware/sensor_node.py
```

### 3. Start the FastAPI Backend
In another terminal, start the FastAPI server:
```bash
python backend/main.py
```
*The API will be available at http://127.0.0.1:8000. You can view the docs at http://127.0.0.1:8000/docs*

### 4. Start the Streamlit Dashboard
In a final terminal, launch the frontend:
```bash
streamlit run frontend/app.py
```
*The dashboard will open automatically in your browser.*

## Raspberry Pi Deployment (Production)
1. Copy the repository to the Raspberry Pi.
2. Install dependencies: `pip install -r requirements.txt`.
3. In `hardware/sensor_node.py`, replace the `MockSensors` import with your actual sensor classes (e.g., `hx711`, `max6675`, `mpu6050`).
4. Run `hardware/sensor_node.py` to start logging.
5. The backend and frontend can run on the Raspberry Pi or on a separate powerful PC on the same network. Adjust the `API_URL` in `frontend/app.py` if running on a separate machine.
