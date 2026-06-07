import random
import math
import time

class MockSensors:
    def __init__(self):
        self.start_time = time.time()
        self.base_temp = 220.0
        self.base_tension = 5.0
        self.base_current = 1.2
        
    def read_all(self):
        # Generate some sine wave patterns + noise
        t = time.time() - self.start_time
        
        # Temp: slowly oscillating around 220C
        temp = self.base_temp + math.sin(t / 10.0) * 2.0 + random.uniform(-0.5, 0.5)
        
        # Tension: usually around 5N
        tension = self.base_tension + random.uniform(-0.2, 0.2)
        
        # Current: varies with some process logic
        current = self.base_current + math.sin(t / 5.0) * 0.1 + random.uniform(-0.05, 0.05)
        
        # Vibration
        vib_x = random.uniform(0.1, 0.5)
        vib_y = random.uniform(0.1, 0.5)
        vib_z = random.uniform(0.5, 1.5)
        
        # Introduce occasional anomalies
        if random.random() < 0.05: # 5% chance of anomaly
            anomaly_type = random.choice(['breakage', 'clog', 'slack'])
            if anomaly_type == 'breakage':
                tension = 0.1 # Tension drops
                current = 0.5 # Motor free spinning
            elif anomaly_type == 'clog':
                current = 2.5 # Motor struggling
                temp += 10.0  # Heat builds up
            elif anomaly_type == 'slack':
                tension = 1.0 # Loose fiber
                
        return {
            "temperature": round(temp, 2),
            "fiber_tension": round(tension, 2),
            "motor_current": round(current, 2),
            "vibration_x": round(vib_x, 3),
            "vibration_y": round(vib_y, 3),
            "vibration_z": round(vib_z, 3)
        }
