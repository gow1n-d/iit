from fastapi import FastAPI, Depends, BackgroundTasks, UploadFile, File, Response, HTTPException, Form
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List, Dict, Any
import uvicorn
import sys
import os
import pandas as pd
import numpy as np
import io
import subprocess

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database import get_db, SensorData, Experiment, DefectAnnotation, AlertHistory, EngineeredFeatures, reset_db
from backend.schemas import (
    SensorDataResponse, PrintStats, LoggingState, 
    ExperimentCreate, ExperimentResponse, 
    AnnotationCreate, AnnotationResponse, 
    AlertResponse, QualityReport
)
from backend.ml_service import predict_defect, extract_engineered_features
from backend.gcode_parser import parse_gcode_and_simulate

app = FastAPI(title="Research Platform - Defect Detection API")

# Global state
LOGGING_ENABLED = False
ACTIVE_EXPERIMENT_ID = None

# --- EXPERIMENTS ---
@app.post("/api/experiments", response_model=ExperimentResponse)
def create_experiment(exp: ExperimentCreate, db: Session = Depends(get_db)):
    db_exp = Experiment(**exp.model_dump())
    db.add(db_exp)
    db.commit()
    db.refresh(db_exp)
    return db_exp

@app.get("/api/experiments", response_model=List[ExperimentResponse])
def get_experiments(db: Session = Depends(get_db)):
    return db.query(Experiment).order_by(Experiment.id.desc()).all()

@app.put("/api/experiments/{exp_id}/status")
def update_experiment_status(exp_id: int, status: str, db: Session = Depends(get_db)):
    global ACTIVE_EXPERIMENT_ID, LOGGING_ENABLED
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
        
    exp.status = status
    if status == "RUNNING":
        exp.start_time = exp.start_time or datetime.utcnow()
        ACTIVE_EXPERIMENT_ID = exp.id
        LOGGING_ENABLED = True
    elif status in ["PAUSED", "COMPLETED"]:
        if status == "COMPLETED":
            exp.end_time = datetime.utcnow()
        if ACTIVE_EXPERIMENT_ID == exp.id:
            ACTIVE_EXPERIMENT_ID = None
            LOGGING_ENABLED = False
            
    db.commit()
    return {"status": exp.status, "experiment_id": exp.id}

# --- CONTROL ---
@app.get("/api/control/logging")
def get_logging_state():
    return {"enabled": LOGGING_ENABLED, "active_experiment_id": ACTIVE_EXPERIMENT_ID}

@app.post("/api/control/logging", response_model=LoggingState)
def set_logging_state(state: LoggingState):
    global LOGGING_ENABLED
    LOGGING_ENABLED = state.enabled
    return {"enabled": LOGGING_ENABLED}

@app.delete("/api/control/reset")
def hard_reset():
    """Wipe all data and recreate tables for a fresh start."""
    global LOGGING_ENABLED, ACTIVE_EXPERIMENT_ID
    LOGGING_ENABLED = False
    ACTIVE_EXPERIMENT_ID = None
    reset_db()
    return {"status": "Database has been completely reset."}

# --- ANNOTATIONS ---
@app.post("/api/annotations", response_model=AnnotationResponse)
def create_annotation(ann: AnnotationCreate, db: Session = Depends(get_db)):
    db_ann = DefectAnnotation(**ann.model_dump())
    db.add(db_ann)
    db.commit()
    db.refresh(db_ann)
    return db_ann

@app.get("/api/annotations/{exp_id}", response_model=List[AnnotationResponse])
def get_annotations(exp_id: int, db: Session = Depends(get_db)):
    return db.query(DefectAnnotation).filter(DefectAnnotation.experiment_id == exp_id).all()

# --- ALERTS ---
def check_and_create_alerts(db: Session, record: SensorData, ml_result: dict):
    alerts_created = []
    
    if record.temperature > 250.0:
        alerts_created.append(("CRITICAL", f"High Temperature: {record.temperature:.1f}°C"))
        
    if record.motor_current > 2.0:
        alerts_created.append(("WARNING", f"Motor Current Spike: {record.motor_current:.2f}A"))
        
    if ml_result.get("confidence", 0) > 0.8 and ml_result.get("defect_label") != "Normal":
        alerts_created.append(("CRITICAL", f"High Defect Probability: {ml_result['defect_label']} ({ml_result['confidence']*100:.1f}%)"))
        
    for level, reason in alerts_created:
        alert = AlertHistory(level=level, trigger_reason=reason)
        db.add(alert)
    db.commit()

@app.get("/api/alerts", response_model=List[AlertResponse])
def get_alerts(limit: int = 20, db: Session = Depends(get_db)):
    return db.query(AlertHistory).order_by(AlertHistory.timestamp.desc()).limit(limit).all()

# --- DATA ACQUISITION & ML ---
@app.get("/api/data/latest")
def get_latest_data(model: str = "xgboost", db: Session = Depends(get_db)):
    record = db.query(SensorData).order_by(SensorData.timestamp.desc()).first()
    if not record:
        return {"error": "No data available"}
    
    data_dict = {
        "temperature": record.temperature,
        "fiber_tension": record.fiber_tension,
        "motor_current": record.motor_current,
        "vibration_x": record.vibration_x,
        "vibration_y": record.vibration_y,
        "vibration_z": record.vibration_z
    }
    
    # 1. Real-time Feature Engineering
    engineered_features = extract_engineered_features(data_dict)
    
    # Save to DB if not already linked (mostly handled by sensor node, but we do ML here)
    # Actually, the ML prediction happens on the latest record.
    ml_result = predict_defect(data_dict, model_type=model)
    
    # 2. Alerts
    check_and_create_alerts(db, record, ml_result)
    
    # Update DB with ML Results
    record.print_status = ml_result["print_status"]
    record.defect_label = ml_result["defect_label"]
    record.confidence_score = ml_result["confidence"]
    db.commit()
    
    return {
        "record": SensorDataResponse.model_validate(record),
        "ml_analysis": ml_result,
        "engineered_features": engineered_features
    }

@app.get("/api/data/history", response_model=List[SensorDataResponse])
def get_historical_data(minutes: int = 5, exp_id: int = None, db: Session = Depends(get_db)):
    query = db.query(SensorData)
    if exp_id:
        query = query.filter(SensorData.experiment_id == exp_id)
    else:
        time_threshold = datetime.utcnow() - timedelta(minutes=minutes)
        query = query.filter(SensorData.timestamp >= time_threshold)
        
    return query.order_by(SensorData.timestamp.asc()).all()

# --- DATASET QUALITY & REPORTS ---
@app.get("/api/data/quality", response_model=QualityReport)
def get_data_quality(exp_id: int = None, db: Session = Depends(get_db)):
    query = db.query(SensorData)
    if exp_id:
        query = query.filter(SensorData.experiment_id == exp_id)
        
    records = query.all()
    if not records:
        return QualityReport(total_records=0, missing_values=0, outliers_detected=0, quality_score=0, recommendations=["No data available to analyze."])
        
    df = pd.DataFrame([{
        "temperature": r.temperature,
        "fiber_tension": r.fiber_tension,
        "motor_current": r.motor_current
    } for r in records])
    
    missing = df.isnull().sum().sum()
    
    # Simple outlier detection (Z-score > 3)
    z_scores = np.abs((df - df.mean()) / df.std())
    outliers = (z_scores > 3).sum().sum()
    
    total = len(df) * 3
    score = 100 - ((missing + outliers) / total * 100) if total > 0 else 100
    
    recs = []
    if missing > 0: recs.append(f"Impute or drop {missing} missing values.")
    if outliers > 0: recs.append(f"Investigate {outliers} potential sensor outliers.")
    if score > 90: recs.append("Dataset is high quality and ready for training.")
    
    return QualityReport(
        total_records=len(df),
        missing_values=int(missing),
        outliers_detected=int(outliers),
        quality_score=max(0, float(score)),
        recommendations=recs
    )

@app.get("/api/report/generate")
def generate_report(exp_id: int, db: Session = Depends(get_db)):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment not found")
        
    records = db.query(SensorData).filter(SensorData.experiment_id == exp_id).all()
    annotations = db.query(DefectAnnotation).filter(DefectAnnotation.experiment_id == exp_id).all()
    
    # For Streamlit, we just return the raw JSON payload. Streamlit will format it as PDF/Excel.
    return {
        "experiment": {
            "name": exp.name,
            "operator": exp.operator_name,
            "material": exp.material_type,
            "duration": str(exp.end_time - exp.start_time) if exp.end_time and exp.start_time else "Running"
        },
        "stats": {
            "total_records": len(records),
            "total_annotations": len(annotations)
        }
    }

# --- EXISTING ENDPOINTS ---
@app.get("/api/data/download")
def download_data(exp_id: int = None, db: Session = Depends(get_db)):
    query = db.query(SensorData)
    if exp_id:
        query = query.filter(SensorData.experiment_id == exp_id)
    records = query.all()
    
    if not records:
        return Response(content="No data available", media_type="text/plain", status_code=404)
    
    df = pd.DataFrame([{
        "timestamp": r.timestamp,
        "experiment_id": r.experiment_id,
        "temperature": r.temperature,
        "fiber_tension": r.fiber_tension,
        "motor_current": r.motor_current,
        "vibration_x": r.vibration_x,
        "vibration_y": r.vibration_y,
        "vibration_z": r.vibration_z,
        "print_status": r.print_status,
        "defect_label": r.defect_label
    } for r in records])
    
    stream = io.StringIO()
    df.to_csv(stream, index=False)
    
    response = Response(content=stream.getvalue(), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=sensor_data_export.csv"
    return response

@app.post("/api/ml/retrain")
def retrain_model(background_tasks: BackgroundTasks):
    def run_training():
        train_script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml", "train.py")
        subprocess.run(["python", train_script, "--retrain"])

    background_tasks.add_task(run_training)
    return {"status": "Retraining started in background"}

@app.post("/api/ml/batch_predict")
async def batch_predict(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    
    results = []
    confidences = []
    
    # If the CSV has no layer info, we could mock it based on index, but we'll leave it to the frontend.
    for _, row in df.iterrows():
        data_dict = {
            "temperature": float(row.get("temperature", 220.0)),
            "fiber_tension": float(row.get("fiber_tension", 5.0)),
            "motor_current": float(row.get("motor_current", 1.2)),
            "vibration_x": float(row.get("vibration_x", 0.2)),
            "vibration_y": float(row.get("vibration_y", 0.2)),
            "vibration_z": float(row.get("vibration_z", 0.8))
        }
        pred = predict_defect(data_dict)
        results.append(pred["defect_label"])
        confidences.append(pred["confidence"])
        
    df["predicted_defect"] = results
    df["confidence_score"] = confidences
    
    stream = io.StringIO()
    df.to_csv(stream, index=False)
    
    response = Response(content=stream.getvalue(), media_type="text/csv")
    response.headers["Content-Disposition"] = f"attachment; filename=annotated_{file.filename}"
    return response

@app.post("/api/ml/analyze_gcode")
async def analyze_gcode(file: UploadFile = File(...)):
    contents = await file.read()
    content_str = contents.decode("utf-8", errors="ignore")
    
    layers = parse_gcode_and_simulate(content_str)
    
    # Predict defect per layer based on simulated sensor features
    for l in layers:
        pred = predict_defect(l["simulated_features"])
        l["predicted_defect"] = pred["defect_label"]
        l["confidence_score"] = pred["confidence"]
        
    return {"status": "success", "total_layers": len(layers), "layers": layers}

@app.post("/api/ml/compare_and_predict")
async def compare_and_predict(exp_id: int = Form(...), file: UploadFile = File(...), db: Session = Depends(get_db)):
    contents = await file.read()
    manipulated_df = pd.read_csv(io.BytesIO(contents))
    
    records = db.query(SensorData).filter(SensorData.experiment_id == exp_id).all()
    if not records:
        raise HTTPException(status_code=404, detail="Experiment data not found")
        
    extracted_df = pd.DataFrame([{
        "temperature": r.temperature,
        "fiber_tension": r.fiber_tension,
        "motor_current": r.motor_current,
        "vibration_x": r.vibration_x,
        "vibration_y": r.vibration_y,
        "vibration_z": r.vibration_z
    } for r in records])
    
    # Calculate stats for comparison
    stats = {
        "extracted": extracted_df.mean(numeric_only=True).to_dict(),
        "manipulated": manipulated_df.mean(numeric_only=True).to_dict() if not manipulated_df.empty else {}
    }
    
    results = []
    confidences = []
    for _, row in manipulated_df.iterrows():
        data_dict = {
            "temperature": float(row.get("temperature", 220.0)),
            "fiber_tension": float(row.get("fiber_tension", 5.0)),
            "motor_current": float(row.get("motor_current", 1.2)),
            "vibration_x": float(row.get("vibration_x", 0.2)),
            "vibration_y": float(row.get("vibration_y", 0.2)),
            "vibration_z": float(row.get("vibration_z", 0.8))
        }
        pred = predict_defect(data_dict)
        results.append(pred["defect_label"])
        confidences.append(pred["confidence"])
        
    manipulated_df["predicted_defect"] = results
    manipulated_df["confidence_score"] = confidences
    
    stream = io.StringIO()
    manipulated_df.to_csv(stream, index=False)
    
    return {
        "status": "success",
        "comparison_stats": stats,
        "csv_data": stream.getvalue()
    }

@app.post("/api/ml/combine_and_predict")
async def combine_and_predict(files: List[UploadFile] = File(...)):
    dfs = []
    for file in files:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        df['source_dimension'] = file.filename
        dfs.append(df)
        
    if not dfs:
        raise HTTPException(status_code=400, detail="No files provided")
        
    combined_df = pd.concat(dfs, ignore_index=True)
    
    results = []
    confidences = []
    for _, row in combined_df.iterrows():
        data_dict = {
            "temperature": float(row.get("temperature", 220.0)),
            "fiber_tension": float(row.get("fiber_tension", 5.0)),
            "motor_current": float(row.get("motor_current", 1.2)),
            "vibration_x": float(row.get("vibration_x", 0.2)),
            "vibration_y": float(row.get("vibration_y", 0.2)),
            "vibration_z": float(row.get("vibration_z", 0.8))
        }
        pred = predict_defect(data_dict)
        results.append(pred["defect_label"])
        confidences.append(pred["confidence"])
        
    combined_df["predicted_defect"] = results
    combined_df["confidence_score"] = confidences
    
    stream = io.StringIO()
    combined_df.to_csv(stream, index=False)
    
    response = Response(content=stream.getvalue(), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=combined_dimensions_predicted.csv"
    return response

@app.get("/api/stats", response_model=PrintStats)
def get_print_stats(db: Session = Depends(get_db)):
    records = db.query(SensorData).all()
    if not records:
        return PrintStats(
            duration_minutes=0.0,
            avg_temperature=0.0,
            avg_tension=0.0,
            peak_current=0.0,
            max_vibration=0.0
        )
    
    start_time = records[0].timestamp
    end_time = records[-1].timestamp
    duration = (end_time - start_time).total_seconds() / 60.0
    
    temps = [r.temperature for r in records]
    tensions = [r.fiber_tension for r in records]
    currents = [r.motor_current for r in records]
    vibes = [max(r.vibration_x, r.vibration_y, r.vibration_z) for r in records]
    
    return PrintStats(
        duration_minutes=duration,
        avg_temperature=sum(temps)/len(temps),
        avg_tension=sum(tensions)/len(tensions),
        peak_current=max(currents),
        max_vibration=max(vibes)
    )

@app.get("/api/analytics")
def get_analytics(db: Session = Depends(get_db)):
    exps = db.query(Experiment).count()
    records = db.query(SensorData).count()
    alerts = db.query(AlertHistory).count()
    defects = db.query(DefectAnnotation).count()
    
    return {
        "total_experiments": exps,
        "total_records": records,
        "total_alerts": alerts,
        "total_defects_annotated": defects
    }

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
