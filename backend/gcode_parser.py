import re
import numpy as np

def parse_gcode_and_simulate(file_content: str):
    """
    Parses a G-code string, groups commands by Z-height (layer),
    and simulates average sensor data for each layer to feed into ML.
    Returns a list of dicts:
    [
        {"layer": 1, "z_height": 0.2, "simulated_features": {...}},
        ...
    ]
    """
    layers = []
    current_z = 0.0
    current_layer = 0
    
    # Track stats per layer
    layer_extrusions = []
    layer_speeds = []
    
    lines = file_content.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith(';'):
            continue
            
        # Extract Z (layer change)
        if 'Z' in line and ('G0' in line or 'G1' in line):
            match = re.search(r'Z([0-9.]+)', line)
            if match:
                z_val = float(match.group(1))
                if z_val > current_z:
                    # Finalize previous layer if exists
                    if layer_speeds:
                        layers.append({
                            "layer": current_layer,
                            "z_height": current_z,
                            "avg_speed": np.mean(layer_speeds),
                            "total_extrusion": sum(layer_extrusions)
                        })
                    current_z = z_val
                    current_layer += 1
                    layer_extrusions = []
                    layer_speeds = []
                    
        # Extract Speed (F) and Extrusion (E)
        if 'G1' in line:
            f_match = re.search(r'F([0-9.]+)', line)
            if f_match:
                # Convert mm/min to mm/s
                layer_speeds.append(float(f_match.group(1)) / 60.0)
            
            e_match = re.search(r'E([0-9.]+)', line)
            if e_match:
                layer_extrusions.append(float(e_match.group(1)))
                
    # Finalize last layer
    if layer_speeds:
        layers.append({
            "layer": current_layer,
            "z_height": current_z,
            "avg_speed": np.mean(layer_speeds),
            "total_extrusion": sum(layer_extrusions)
        })
        
    # Simulate Sensor Data per Layer
    # We map G-code parameters to expected ranges of our physical sensors
    results = []
    for l in layers:
        speed = l.get("avg_speed", 30.0)
        
        # Base values
        temp = 240.0 + np.random.normal(0, 2.0)
        tension = 5.0 + np.random.normal(0, 0.5)
        current = 1.2 + np.random.normal(0, 0.1)
        vib_x = 0.2 + np.random.normal(0, 0.05)
        vib_y = 0.2 + np.random.normal(0, 0.05)
        vib_z = 0.8 + np.random.normal(0, 0.1)
        
        # Adjust based on speed (heuristic simulation)
        if speed > 50.0:
            tension += 2.0  # Higher tension at high speeds
            vib_x += 0.3
            vib_y += 0.3
            current += 0.5
            
        if speed < 15.0:
            temp += 5.0 # Hotter if moving slow
            
        sim_features = {
            "temperature": round(temp, 2),
            "fiber_tension": round(tension, 2),
            "motor_current": round(current, 2),
            "vibration_x": round(vib_x, 2),
            "vibration_y": round(vib_y, 2),
            "vibration_z": round(vib_z, 2)
        }
        
        l["simulated_features"] = sim_features
        results.append(l)
        
    return results
