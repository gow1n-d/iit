from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional, List

class ExperimentCreate(BaseModel):
    name: str = Field(..., description="Name of the experiment")
    material_type: str = Field(..., description="Carbon fiber type, PLA, etc.")
    printer_name: str = Field(..., description="Printer model or ID")
    operator_name: str = Field(..., description="Name of operator")
    nozzle_temperature: float
    bed_temperature: float
    print_speed: float
    layer_height: float
    flow_rate: float
    infill_percentage: float
    notes: Optional[str] = None

class ExperimentResponse(ExperimentCreate):
    id: int
    status: str
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    class Config:
        from_attributes = True

class AnnotationCreate(BaseModel):
    experiment_id: int
    defect_type: str
    notes: Optional[str] = None

class AnnotationResponse(AnnotationCreate):
    id: int
    timestamp: datetime
    
    class Config:
        from_attributes = True

class AlertResponse(BaseModel):
    id: int
    timestamp: datetime
    level: str
    trigger_reason: str
    is_acknowledged: int
    
    class Config:
        from_attributes = True

class QualityReport(BaseModel):
    total_records: int
    missing_values: int
    outliers_detected: int
    quality_score: float # 0 to 100
    recommendations: List[str]

class SensorDataCreate(BaseModel):
    timestamp: Optional[datetime] = None
    experiment_id: Optional[int] = None
    temperature: float = Field(..., description="Nozzle Temperature (°C)")
    fiber_tension: float = Field(..., description="Fiber Tension (N)")
    motor_current: float = Field(..., description="Motor Current (A)")
    vibration_x: float = Field(..., description="Vibration X-axis")
    vibration_y: float = Field(..., description="Vibration Y-axis")
    vibration_z: float = Field(..., description="Vibration Z-axis")
    print_status: str = "NORMAL"
    defect_label: str = "Normal"
    confidence_score: Optional[float] = None

class SensorDataResponse(SensorDataCreate):
    id: int
    timestamp: datetime

    class Config:
        from_attributes = True

class PrintStats(BaseModel):
    duration_minutes: float
    avg_temperature: float
    avg_tension: float
    peak_current: float
    max_vibration: float

class LoggingState(BaseModel):
    enabled: bool
