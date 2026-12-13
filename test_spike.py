import pandas as pd
import os

file_path = "data/live_readings.csv"

if not os.path.exists(file_path):
    print("Live readings file not found.")
    raise SystemExit

df = pd.read_csv(file_path)

if df.empty:
    print("No live readings available.")
    raise SystemExit

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

# Find the latest reading for a meter
latest = df.sort_values("timestamp").iloc[-1]

previous_energy = float(latest["energy_kwh"])

# Create a reading more than 3 times higher
spike_energy = max(previous_energy * 4, 4.0)

test_reading = pd.DataFrame([{
    "meter_id": latest["meter_id"],
    "timestamp": (
        latest["timestamp"] + pd.Timedelta(seconds=5)
    ).strftime("%Y-%m-%d %H:%M:%S"),
    "energy_kwh": spike_energy,
    "voltage_v": 220,
    "current_a": 5
}])

test_reading.to_csv(
    file_path,
    mode="a",
    header=False,
    index=False
)

print("================================")
print("RAMA GRID SPIKE TEST CREATED")
print("================================")
print("Meter:", latest["meter_id"])
print("Previous energy:", previous_energy, "kWh")
print("Test energy:", spike_energy, "kWh")
print("Expected result: SUDDEN USAGE SPIKE")