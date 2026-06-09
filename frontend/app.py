import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
import plotly.express as px
import time
from datetime import datetime
import io

st.set_page_config(
    page_title="Research Platform: Defect Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000/api"
REFRESH_RATE = 1.0

# --- CSS ---
st.markdown("""
    <style>
    .metric-card {
        background-color: #1e1e2e;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.5);
        text-align: center;
        border: 1px solid #333;
    }
    .metric-value { font-size: 2rem; font-weight: bold; color: #00ffcc; }
    .metric-label { font-size: 1rem; color: #aaa; }
    .status-normal { color: #00ff00; font-weight: bold; }
    .status-warning { color: #ffaa00; font-weight: bold; }
    .status-defect { color: #ff0000; font-weight: bold; }
    .alert-critical { border-left: 5px solid red; padding-left: 10px; margin-bottom: 10px; background: rgba(255,0,0,0.1); padding: 10px; border-radius: 5px; }
    .alert-warning { border-left: 5px solid orange; padding-left: 10px; margin-bottom: 10px; background: rgba(255,165,0,0.1); padding: 10px; border-radius: 5px; }
    .alert-info { border-left: 5px solid #00ffcc; padding-left: 10px; margin-bottom: 10px; background: rgba(0,255,204,0.1); padding: 10px; border-radius: 5px; }
    </style>
""", unsafe_allow_html=True)

# --- UTILITY ---
def fetch_json(endpoint):
    try:
        response = requests.get(f"{API_URL}/{endpoint}", timeout=2)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None

def post_json(endpoint, payload):
    try:
        response = requests.post(f"{API_URL}/{endpoint}", json=payload, timeout=2)
        return response.status_code == 200 or response.status_code == 201
    except:
        return False

def put_json(endpoint, payload=None):
    try:
        response = requests.put(f"{API_URL}/{endpoint}", json=payload, timeout=2)
        return response.status_code == 200
    except:
        return False

def delete_json(endpoint):
    try:
        response = requests.delete(f"{API_URL}/{endpoint}", timeout=5)
        return response.status_code == 200
    except:
        return False

# --- SIDEBAR: ALERTS & CONFIG ---
st.sidebar.title("🚨 Alert System")
alerts = fetch_json("alerts?limit=5")
if alerts:
    for a in alerts:
        css_class = f"alert-{a['level'].lower()}"
        icon = "🔴" if a['level'] == "CRITICAL" else "🟠" if a['level'] == "WARNING" else "🔵"
        st.sidebar.markdown(f"""
        <div class="{css_class}">
            <b>{icon} {a['level']}</b><br/>
            <small>{a['timestamp'][:19].replace('T', ' ')}</small><br/>
            {a['trigger_reason']}
        </div>
        """, unsafe_allow_html=True)
else:
    st.sidebar.info("No active alerts.")

st.sidebar.markdown("---")
st.sidebar.title("⚙️ Settings")
auto_refresh = st.sidebar.checkbox("Auto-Refresh Live Monitor", value=True)
model_selection = st.sidebar.selectbox(
    "Active ML Model",
    ["xgboost", "random_forest", "1d_cnn", "lstm", "cnn_lstm"],
    help="Traditional models (XGBoost, RF) use single-sample snapshots. Deep learning models (CNN, LSTM, CNN-LSTM) use a sliding window of 10 timesteps."
)

st.sidebar.markdown("---")
st.sidebar.title("🗄️ Database")
if st.sidebar.button("🗑️ Clear All Data (Hard Reset)", type="secondary"):
    if delete_json("control/reset"):
        st.sidebar.success("Database wiped! All data cleared.")
        time.sleep(0.5)
        st.rerun()
    else:
        st.sidebar.error("Failed to reset database. Is the backend running?")

# --- MAIN UI ---
st.title("🔬 Advanced In-Situ Defect Detection Platform")
st.markdown("Continuous Carbon Fiber 3D Printing Research Dashboard")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Analytics", "🧪 Experiments", "🔴 Live Monitor & Annotate", "🧠 Explainable AI", "📑 Quality & Reports", "📂 Batch & Pre-Print Analysis", "🔄 Data Fusion & Comparison"
])

# -------------------------------------
# TAB 1: RESEARCH ANALYTICS
# -------------------------------------
with tab1:
    st.header("Research Analytics Dashboard")
    analytics = fetch_json("analytics")
    
    if analytics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Experiments", analytics.get("total_experiments", 0))
        c2.metric("Total Sensor Records", f"{analytics.get('total_records', 0):,}")
        c3.metric("Defects Annotated", analytics.get("total_defects_annotated", 0))
        c4.metric("Total Alerts Generated", analytics.get("total_alerts", 0))
        
        st.subheader("Sensor Health Monitoring")
        # Mocking sensor health based on latest data timestamp
        latest = fetch_json(f"data/latest?model={model_selection}")
        if latest and "record" in latest:
            t_str = latest["record"]["timestamp"]
            t_diff = (datetime.utcnow() - datetime.fromisoformat(t_str)).total_seconds()
            status = "🟢 Online" if t_diff < 5 else "🔴 Offline"
            st.markdown(f"**Sensor Node Status:** {status} (Last update: {t_diff:.1f}s ago)")
        else:
            st.markdown("**Sensor Node Status:** 🔴 Offline")
    else:
        st.info("Analytics API not reachable.")

# -------------------------------------
# TAB 2: EXPERIMENTS
# -------------------------------------
with tab2:
    st.header("Experiment Control")
    
    col_new, col_hist = st.columns([1, 1])
    
    with col_new:
        st.subheader("Create New Experiment")
        with st.form("new_exp_form"):
            e_name = st.text_input("Experiment Name", value=f"Exp_{datetime.now().strftime('%Y%m%d_%H%M')}")
            e_mat = st.text_input("Material Type", value="PA6-CF")
            e_oper = st.text_input("Operator Name", value="Researcher")
            e_print = st.text_input("Printer Name", value="Markforged Mark Two")
            
            c1, c2 = st.columns(2)
            e_ntemp = c1.number_input("Nozzle Temp (°C)", value=275.0)
            e_btemp = c2.number_input("Bed Temp (°C)", value=80.0)
            e_speed = c1.number_input("Print Speed (mm/s)", value=50.0)
            e_layer = c2.number_input("Layer Height (mm)", value=0.125)
            e_flow = c1.number_input("Flow Rate (%)", value=100.0)
            e_infill = c2.number_input("Infill (%)", value=37.0)
            
            st.markdown("**Active Sensors:**")
            sc1, sc2, sc3 = st.columns(3)
            sensor_temp = sc1.checkbox("Temperature", value=True)
            sensor_tension = sc2.checkbox("Fiber Tension", value=True)
            sensor_current = sc3.checkbox("Motor Current", value=True)
            sensor_vib_x = sc1.checkbox("Vibration X", value=True)
            sensor_vib_y = sc2.checkbox("Vibration Y", value=True)
            sensor_vib_z = sc3.checkbox("Vibration Z", value=True)
            
            e_notes = st.text_area("Notes")
            
            # Append sensor config to notes
            active_sensors = []
            if sensor_temp: active_sensors.append("temp")
            if sensor_tension: active_sensors.append("tension")
            if sensor_current: active_sensors.append("current")
            if sensor_vib_x: active_sensors.append("vib_x")
            if sensor_vib_y: active_sensors.append("vib_y")
            if sensor_vib_z: active_sensors.append("vib_z")
            
            if st.form_submit_button("Create Experiment"):
                sensor_note = f"[SENSORS: {','.join(active_sensors)}]"
                full_notes = f"{sensor_note} {e_notes}" if e_notes else sensor_note
                payload = {
                    "name": e_name, "material_type": e_mat, "operator_name": e_oper, "printer_name": e_print,
                    "nozzle_temperature": e_ntemp, "bed_temperature": e_btemp, "print_speed": e_speed,
                    "layer_height": e_layer, "flow_rate": e_flow, "infill_percentage": e_infill, "notes": full_notes
                }
                if post_json("experiments", payload):
                    st.success("Experiment Created!")
                else:
                    st.error("Failed to create experiment.")

    with col_hist:
        st.subheader("Experiment History")
        exps = fetch_json("experiments")
        if exps:
            df_exps = pd.DataFrame(exps)
            st.dataframe(df_exps[["id", "name", "status", "start_time", "end_time"]], hide_index=True)
            
            # Control Active Experiment
            st.markdown("---")
            st.markdown("#### Control Panel")
            active_id = st.number_input("Target Experiment ID", min_value=1, value=exps[0]['id'] if exps else 1)
            
            c1, c2, c3 = st.columns(3)
            if c1.button("▶️ Start / Resume"):
                if put_json(f"experiments/{active_id}/status?status=RUNNING"):
                    st.success(f"Experiment {active_id} Started.")
            if c2.button("⏸️ Pause"):
                if put_json(f"experiments/{active_id}/status?status=PAUSED"):
                    st.warning(f"Experiment {active_id} Paused.")
            if c3.button("⏹️ Stop / Complete"):
                if put_json(f"experiments/{active_id}/status?status=COMPLETED"):
                    st.info(f"Experiment {active_id} Completed.")
        else:
            st.info("No experiments found.")

# -------------------------------------
# TAB 3: LIVE MONITORING & ANNOTATION
# -------------------------------------
with tab3:
    log_state = fetch_json("control/logging")
    is_logging = log_state.get("enabled", False) if log_state else False
    active_exp = log_state.get("active_experiment_id", None) if log_state else None
    
    if is_logging:
        st.success(f"🔴 Live Data Collection Active (Experiment ID: {active_exp})")
        st.info("💡 Note: Data is automatically being extracted and saved to real-time CSVs in the `data/` folder.")
    else:
        st.warning("⏸️ Data Collection Paused. Go to 'Experiments' tab to start an experiment.")
        
    placeholder = st.empty()
    with placeholder.container():
        latest_data = fetch_json(f"data/latest?model={model_selection}")
        
        if latest_data and "record" in latest_data:
            rec = latest_data["record"]
            ml = latest_data["ml_analysis"]
            eng = latest_data.get("engineered_features", {})
            
            # Show model note if using DL
            model_note = ml.get("model_note", None)
            if model_note:
                st.caption(f"🧠 {model_note}")
            
            # Metrics
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.markdown(f'<div class="metric-card"><div class="metric-label">Temp (°C)</div><div class="metric-value">{rec["temperature"]:.1f}</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div class="metric-label">Tension (N)</div><div class="metric-value">{rec["fiber_tension"]:.2f}</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-card"><div class="metric-label">Current (A)</div><div class="metric-value">{rec["motor_current"]:.2f}</div></div>', unsafe_allow_html=True)
            vib_max = max(rec["vibration_x"], rec["vibration_y"], rec["vibration_z"])
            c4.markdown(f'<div class="metric-card"><div class="metric-label">Vibration Peak</div><div class="metric-value">{vib_max:.2f}</div></div>', unsafe_allow_html=True)
            
            s_class = f"status-{ml['print_status'].lower()}"
            c5.markdown(f'<div class="metric-card"><div class="metric-label">AI Status</div><div class="metric-value {s_class}">{ml["print_status"]}</div></div>', unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Two columns: Charts and Annotation
            chart_col, ann_col = st.columns([3, 1])
            
            with chart_col:
                st.subheader("Live Sensor Streams (Isolated)")
                hist = fetch_json("data/history?minutes=1")
                if hist:
                    df_hist = pd.DataFrame(hist)
                    
                    # --- Chart 1: Temperature ---
                    fig_temp = go.Figure()
                    fig_temp.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['temperature'],
                        name='Temperature', line=dict(color='#ff6b6b', width=2),
                        fill='tozeroy', fillcolor='rgba(255,107,107,0.1)'
                    ))
                    fig_temp.update_layout(
                        height=220, template="plotly_dark",
                        margin=dict(l=0, r=0, t=35, b=0),
                        title="🌡️ Temperature (°C)",
                        yaxis_title="°C"
                    )
                    st.plotly_chart(fig_temp, use_container_width=True)
                    
                    # --- Chart 2: Fiber Tension ---
                    fig_tension = go.Figure()
                    fig_tension.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['fiber_tension'],
                        name='Fiber Tension', line=dict(color='#51cf66', width=2),
                        fill='tozeroy', fillcolor='rgba(81,207,102,0.1)'
                    ))
                    fig_tension.update_layout(
                        height=220, template="plotly_dark",
                        margin=dict(l=0, r=0, t=35, b=0),
                        title="🧵 Fiber Tension (N)",
                        yaxis_title="N"
                    )
                    st.plotly_chart(fig_tension, use_container_width=True)
                    
                    # --- Chart 3: Motor Current ---
                    fig_current = go.Figure()
                    fig_current.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['motor_current'],
                        name='Motor Current', line=dict(color='#339af0', width=2),
                        fill='tozeroy', fillcolor='rgba(51,154,240,0.1)'
                    ))
                    fig_current.update_layout(
                        height=220, template="plotly_dark",
                        margin=dict(l=0, r=0, t=35, b=0),
                        title="⚡ Motor Current (A)",
                        yaxis_title="A"
                    )
                    st.plotly_chart(fig_current, use_container_width=True)
                    
                    # --- Chart 4: Vibration (X, Y, Z) ---
                    fig_vib = go.Figure()
                    fig_vib.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['vibration_x'],
                        name='Vib X', line=dict(color='#ffd43b', width=1.5)
                    ))
                    fig_vib.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['vibration_y'],
                        name='Vib Y', line=dict(color='#ff922b', width=1.5)
                    ))
                    fig_vib.add_trace(go.Scatter(
                        x=df_hist['timestamp'], y=df_hist['vibration_z'],
                        name='Vib Z', line=dict(color='#cc5de8', width=2)
                    ))
                    fig_vib.update_layout(
                        height=220, template="plotly_dark",
                        margin=dict(l=0, r=0, t=35, b=0),
                        title="📳 Vibration (X, Y, Z)",
                        yaxis_title="g"
                    )
                    st.plotly_chart(fig_vib, use_container_width=True)
            
            with ann_col:
                st.subheader("Defect Annotation")
                st.markdown("Click to log a defect for ML training.")
                
                def log_defect(def_type):
                    if not active_exp:
                        st.error("No active experiment.")
                        return
                    post_json("annotations", {"experiment_id": active_exp, "defect_type": def_type, "notes": "UI click"})
                    st.success(f"Logged: {def_type}")

                if st.button("✂️ Fiber Breakage"): log_defect("Fiber Breakage")
                if st.button("〰️ Fiber Slack"): log_defect("Fiber Slack")
                if st.button("🚫 Nozzle Clog"): log_defect("Nozzle Clog")
                if st.button("🧇 Delamination"): log_defect("Delamination")
                if st.button("📉 Under Extrusion"): log_defect("Under Extrusion")
                
        else:
            st.info("Waiting for data...")

# -------------------------------------
# TAB 4: EXPLAINABLE AI (SHAP)
# -------------------------------------
with tab4:
    st.header("Explainable AI Module (SHAP)")
    st.markdown("Understand why the AI makes specific defect predictions in real-time.")
    
    if latest_data and "ml_analysis" in latest_data:
        ml = latest_data["ml_analysis"]
        st.markdown(f"**Current Prediction:** {ml['defect_label']} ({ml['confidence']*100:.1f}%)")
        
        mi = ml.get("most_influential_sensor", "Unknown")
        cp = ml.get("contribution_percentage", 0)
        st.info(f"**Insights:** {mi} contributed {cp:.1f}% to this prediction.")
        
        model_note = ml.get("model_note", None)
        if model_note:
            st.caption(f"🧠 {model_note} — Note: DL models show feature magnitude-based attribution instead of SHAP values.")
        
        shap_vals = ml.get("shap_values", {})
        if shap_vals:
            features = list(shap_vals.keys())
            values = list(shap_vals.values())
            
            fig = px.bar(
                x=values, y=features, orientation='h',
                color=values, color_continuous_scale=["blue", "red"],
                title="SHAP Feature Importance (Current Tick)"
            )
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("*Note: Complex SHAP Force and Summary plots are calculated on the backend but rendered here as simplified bar traces for performance on the dashboard.*")

# -------------------------------------
# TAB 5: QUALITY & REPORTS
# -------------------------------------
with tab5:
    st.header("Dataset Quality & Reporting")
    
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Data Quality Analyzer")
        exp_id_qual = st.number_input("Experiment ID for Quality Check", min_value=1, value=1)
        if st.button("Run Analyzer"):
            qual = fetch_json(f"data/quality?exp_id={exp_id_qual}")
            if qual:
                score = qual['quality_score']
                color = "green" if score > 90 else "orange" if score > 70 else "red"
                st.markdown(f"### Quality Score: <span style='color:{color}'>{score:.1f}%</span>", unsafe_allow_html=True)
                st.write(f"Total Records: {qual['total_records']}")
                st.write(f"Missing Values: {qual['missing_values']}")
                st.write(f"Outliers: {qual['outliers_detected']}")
                
                st.markdown("**Recommendations:**")
                for r in qual['recommendations']:
                    st.markdown(f"- {r}")

    with c2:
        st.subheader("Research Report Generator")
        exp_id_rep = st.number_input("Experiment ID for Report", min_value=1, value=1)
        if st.button("Generate Payload"):
            rep = fetch_json(f"report/generate?exp_id={exp_id_rep}")
            if rep:
                st.json(rep)
                st.download_button("Download Report (JSON)", data=str(rep), file_name=f"report_exp_{exp_id_rep}.json")
                st.markdown("*Note: JSON payload is ready to be parsed into PDF/Excel using OS-level tools.*")

# -------------------------------------
# TAB 6: BATCH & PRE-PRINT ANALYSIS
# -------------------------------------
with tab6:
    st.header("Object Upload & Layer Prediction")
    
    col_csv, col_gcode = st.columns(2)
    
    with col_csv:
        st.subheader("1. Offline Sensor Log Analysis (CSV)")
        st.markdown("Upload a historical sensor log to batch predict defects.")
        csv_file = st.file_uploader("Upload CSV", type=["csv"], key="csv_upload")
        if csv_file is not None and st.button("Analyze CSV"):
            with st.spinner("Analyzing..."):
                try:
                    files = {"file": (csv_file.name, csv_file.getvalue(), "text/csv")}
                    response = requests.post(f"{API_URL}/ml/batch_predict", files=files)
                    if response.status_code == 200:
                        df_res = pd.read_csv(io.StringIO(response.text))
                        st.success("Analysis Complete!")
                        st.dataframe(df_res.head(10))
                        
                        if "predicted_defect" in df_res.columns:
                            defect_counts = df_res["predicted_defect"].value_counts().reset_index()
                            defect_counts.columns = ["Defect Type", "Count"]
                            fig = px.pie(defect_counts, names="Defect Type", values="Count", title="Predicted Defects Distribution")
                            fig.update_layout(template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                            
                        st.download_button("Download Annotated CSV", data=response.text, file_name=f"analyzed_{csv_file.name}")
                    else:
                        st.error("Failed to analyze CSV.")
                except Exception as e:
                    st.error(f"Error: {e}")

    with col_gcode:
        st.subheader("2. Pre-Print Risk Analysis (G-Code)")
        st.markdown("Upload a sliced G-code file to simulate sensor responses and predict defect risks per layer.")
        gcode_file = st.file_uploader("Upload G-Code", type=["gcode", "txt"], key="gcode_upload")
        if gcode_file is not None and st.button("Analyze G-Code"):
            with st.spinner("Simulating and Predicting..."):
                try:
                    files = {"file": (gcode_file.name, gcode_file.getvalue(), "text/plain")}
                    response = requests.post(f"{API_URL}/ml/analyze_gcode", files=files)
                    if response.status_code == 200:
                        res_json = response.json()
                        st.success(f"Analyzed {res_json.get('total_layers', 0)} layers.")
                        
                        layers_data = res_json.get("layers", [])
                        if layers_data:
                            df_layers = pd.DataFrame(layers_data)
                            st.dataframe(df_layers[["layer", "z_height", "avg_speed", "predicted_defect", "confidence_score"]].head(10))
                            
                            fig = px.bar(df_layers, x="layer", y="confidence_score", color="predicted_defect", title="Defect Risk by Layer")
                            fig.update_layout(template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error("Failed to analyze G-Code.")
                except Exception as e:
                    st.error(f"Error: {e}")

# -------------------------------------
# TAB 7: DATA FUSION & COMPARISON
# -------------------------------------
with tab7:
    st.header("Data Fusion & Comparison")
    
    col_comp, col_comb = st.columns(2)
    
    with col_comp:
        st.subheader("1. Compare Manipulated Data")
        st.markdown("Upload manipulated/external data (CSV) and compare it against an extracted experiment.")
        
        exps = fetch_json("experiments")
        exp_id_options = [e['id'] for e in exps] if exps else [1]
        target_exp_id = st.selectbox("Select Extracted Experiment to Compare Against", exp_id_options)
        
        manip_file = st.file_uploader("Upload Manipulated Data (CSV)", type=["csv"], key="manip_upload")
        
        if manip_file and st.button("Compare and Predict"):
            with st.spinner("Comparing..."):
                try:
                    files = {"file": (manip_file.name, manip_file.getvalue(), "text/csv")}
                    data = {"exp_id": str(target_exp_id)}
                    response = requests.post(f"{API_URL}/ml/compare_and_predict", files=files, data=data)
                    
                    if response.status_code == 200:
                        res_json = response.json()
                        st.success("Comparison Complete!")
                        
                        stats = res_json.get("comparison_stats", {})
                        if stats:
                            df_stats = pd.DataFrame(stats).T
                            st.markdown("#### Mean Values Comparison")
                            st.dataframe(df_stats)
                            
                        csv_data = res_json.get("csv_data", "")
                        df_res = pd.read_csv(io.StringIO(csv_data))
                        
                        if "predicted_defect" in df_res.columns:
                            defect_counts = df_res["predicted_defect"].value_counts().reset_index()
                            defect_counts.columns = ["Defect Type", "Count"]
                            fig = px.bar(defect_counts, x="Defect Type", y="Count", title="Predicted Defects in Manipulated Data", color="Defect Type")
                            fig.update_layout(template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                            
                        st.download_button("Download Annotated Manipulated Data", data=csv_data, file_name=f"compared_{manip_file.name}")
                    else:
                        st.error(f"Failed to compare. Error: {response.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

    with col_comb:
        st.subheader("2. Combine Multi-Dimensional Data")
        st.markdown("Upload multiple extracted data files from different objects/dimensions to combine and predict.")
        
        multi_files = st.file_uploader("Upload Multiple CSVs", type=["csv"], accept_multiple_files=True, key="multi_upload")
        
        if multi_files and st.button("Combine and Predict"):
            with st.spinner("Combining datasets..."):
                try:
                    files = [("files", (f.name, f.getvalue(), "text/csv")) for f in multi_files]
                    response = requests.post(f"{API_URL}/ml/combine_and_predict", files=files)
                    
                    if response.status_code == 200:
                        st.success("Combination Complete!")
                        
                        df_combined = pd.read_csv(io.StringIO(response.text))
                        st.markdown(f"**Total Records in Combined Data:** {len(df_combined)}")
                        
                        if "predicted_defect" in df_combined.columns and "source_dimension" in df_combined.columns:
                            defect_dist = df_combined.groupby(["source_dimension", "predicted_defect"]).size().reset_index(name="Count")
                            fig = px.bar(defect_dist, x="source_dimension", y="Count", color="predicted_defect", title="Defects per Object Dimension", barmode="stack")
                            fig.update_layout(template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                            
                        st.download_button("Download Combined Dataset", data=response.text, file_name="combined_dimensions_predicted.csv")
                    else:
                        st.error("Failed to combine data.")
                except Exception as e:
                    st.error(f"Error: {e}")

# Handle Auto-refresh
if auto_refresh:
    time.sleep(REFRESH_RATE)
    st.rerun()
