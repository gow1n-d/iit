import os
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
if not os.path.exists(DB_DIR):
    os.makedirs(DB_DIR)

SQLALCHEMY_DATABASE_URL = f"sqlite:///{os.path.join(DB_DIR, 'sensors.db')}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class Experiment(Base):
    __tablename__ = "experiments"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    material_type = Column(String)
    printer_name = Column(String)
    operator_name = Column(String)
    nozzle_temperature = Column(Float)
    bed_temperature = Column(Float)
    print_speed = Column(Float)
    layer_height = Column(Float)
    flow_rate = Column(Float)
    infill_percentage = Column(Float)
    notes = Column(Text, nullable=True)
    status = Column(String, default="CREATED") # CREATED, RUNNING, PAUSED, COMPLETED
    start_time = Column(DateTime, nullable=True)
    end_time = Column(DateTime, nullable=True)
    
    sensor_data = relationship("SensorData", back_populates="experiment")
    annotations = relationship("DefectAnnotation", back_populates="experiment")

class SensorData(Base):
    __tablename__ = "sensor_data"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=True)
    
    temperature = Column(Float)
    fiber_tension = Column(Float)
    motor_current = Column(Float)
    vibration_x = Column(Float)
    vibration_y = Column(Float)
    vibration_z = Column(Float)
    
    print_status = Column(String)  # NORMAL, WARNING, DEFECT
    defect_label = Column(String)  # Normal, Fiber Breakage, Nozzle Clogging, etc.
    confidence_score = Column(Float, nullable=True)
    
    experiment = relationship("Experiment", back_populates="sensor_data")
    features = relationship("EngineeredFeatures", back_populates="sensor", uselist=False)

class EngineeredFeatures(Base):
    __tablename__ = "engineered_features"
    
    id = Column(Integer, primary_key=True, index=True)
    sensor_data_id = Column(Integer, ForeignKey("sensor_data.id"))
    
    temp_rolling_mean_10s = Column(Float, nullable=True)
    tension_variance_10s = Column(Float, nullable=True)
    vibration_rms = Column(Float, nullable=True)
    current_rate_of_change = Column(Float, nullable=True)
    fft_peak_freq = Column(Float, nullable=True)
    
    sensor = relationship("SensorData", back_populates="features")

class DefectAnnotation(Base):
    __tablename__ = "defect_annotations"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"))
    defect_type = Column(String)
    notes = Column(Text, nullable=True)
    
    experiment = relationship("Experiment", back_populates="annotations")

class AlertHistory(Base):
    __tablename__ = "alert_history"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    level = Column(String) # INFO, WARNING, CRITICAL
    trigger_reason = Column(String)
    is_acknowledged = Column(Integer, default=0) # SQLite boolean

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def reset_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")
