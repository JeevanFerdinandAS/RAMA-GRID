
import csv
import os
import random
import time
from datetime import datetime

FILE_PATH = os.path.join("data", "live_readings.csv")

os.makedirs("data", exist_ok=True)

columns = [
    "meter_id",
    "timestamp",
    "energy_kwh",
    "voltage_v",
    "current_a"
]

if not os.path.exists(FILE_PATH):
    with open(FILE_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()


def add_reading(meter, energy, voltage, current):
    reading = {
        "meter_id": meter,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "energy_kwh": energy,
        "voltage_v": voltage,
        "current_a": current
    }

    with open(FILE_PATH, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writerow(reading)

    print(
        f"{reading['timestamp']} | "
        f"{meter} | "
        f"{energy} kWh | "
        f"{voltage} V | "
        f"{current} A"
    )


print("=" * 45)
print("       RAMA GRID LIVE SIMULATOR")
print("=" * 45)

# CONTROLLED ENERGY SPIKE TEST
print("\nRunning controlled energy spike test...")

test_meter = "M003"

# First reading: normal consumption
add_reading(test_meter, 1.00, 230, 5.0)

time.sleep(5)

# Second reading: more than 3 times the previous reading
add_reading(test_meter, 4.00, 230, 8.0)

print("\nControlled spike test readings generated!")
print("Expected alert: SUDDEN USAGE SPIKE - M003\n")

meters = ["M001", "M002", "M003"]

print("Generating regular live readings...")
print("Press CTRL + C to stop.\n")

try:
    while True:
        meter = random.choice(meters)

        energy = round(random.uniform(0.3, 2.5), 2)
        voltage = random.randint(215, 245)
        current = round(random.uniform(1.5, 10.0), 1)

        if random.random() < 0.15:
            anomaly_type = random.choice([
                "high_energy",
                "low_voltage",
                "high_current"
            ])

            if anomaly_type == "high_energy":
                energy = round(random.uniform(5.0, 8.0), 2)

            elif anomaly_type == "low_voltage":
                voltage = random.randint(170, 195)

            elif anomaly_type == "high_current":
                current = round(random.uniform(16.0, 25.0), 1)

        add_reading(meter, energy, voltage, current)

        time.sleep(5)

except KeyboardInterrupt:
    print("\nLive simulation stopped.")
