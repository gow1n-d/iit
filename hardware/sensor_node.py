import sys
import os
import time
import csv
import requests
from datetime import datetime, timezone

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import SessionLocal, SensorData, init_db
from hardware.mock_sensors import MockSensors

# Configuration
CSV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SAMPLING_RATE_HZ = 10  # Configurable from 1 to 100 Hz
API_URL = "http://127.0.0.1:8000/api/control/logging"

def get_csv_filename(exp_id):
    date_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(CSV_DIR, f"sensor_log_exp{exp_id}_{date_str}.csv")

def check_logging_state():
    try:
        response = requests.get(API_URL, timeout=1)
        if response.status_code == 200:
            data = response.json()
            return data.get("enabled", False), data.get("active_experiment_id", None)
    except:
        pass
    return False, None

def main():
    print("Initializing Database...")
    init_db()
    
    print("Initializing Sensors...")
    sensors = MockSensors()
    
    if not os.path.exists(CSV_DIR):
        os.makedirs(CSV_DIR)
        
    print(f"Starting Data Acquisition Node at {SAMPLING_RATE_HZ} Hz...")
    print("Waiting for 'Start Logging' signal from dashboard...")
    
    try:
        while True:
            # Check if logging is enabled via API
            logging_enabled, active_exp_id = check_logging_state()
            
            if logging_enabled and active_exp_id is not None:
                # 1. Read Sensors
                data = sensors.read_all()
                now = datetime.now(timezone.utc)
                
                # 2. Write to SQLite
                db = SessionLocal()
                try:
                    new_record = SensorData(
                        timestamp=now,
                        experiment_id=active_exp_id,
                        temperature=data["temperature"],
                        fiber_tension=data["fiber_tension"],
                        motor_current=data["motor_current"],
                        vibration_x=data["vibration_x"],
                        vibration_y=data["vibration_y"],
                        vibration_z=data["vibration_z"],
                        print_status="NORMAL",
                        defect_label="Normal"
                    )
                    db.add(new_record)
                    db.commit()
                except Exception as e:
                    print(f"DB Error: {e}")
                finally:
                    db.close()
                    
                # 3. Write to CSV
                csv_file = get_csv_filename(active_exp_id)
                file_exists = os.path.isfile(csv_file)
                try:
                    with open(csv_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(["timestamp", "experiment_id", "temperature", "fiber_tension", "motor_current", "vibration_x", "vibration_y", "vibration_z"])
                        writer.writerow([
                            now.isoformat(),
                            active_exp_id,
                            data["temperature"],
                            data["fiber_tension"],
                            data["motor_current"],
                            data["vibration_x"],
                            data["vibration_y"],
                            data["vibration_z"]
                        ])
                except Exception as e:
                    print(f"CSV Error: {e}")
            
            # Sleep to maintain sampling rate
            time.sleep(1.0 / SAMPLING_RATE_HZ)
            
    except KeyboardInterrupt:
        print("\nData acquisition stopped.")

if __name__ == "__main__":
    main()
