
import csv

# RAMA GRID - Anomaly Detection Engine

file_path = "data/electricity_readings.csv"

print("======================================")
print("       RAMA GRID DETECTION ENGINE")
print("======================================")

with open(file_path, "r") as file:

    reader = csv.DictReader(file)

    for row in reader:

        meter = row["meter_id"]
        time = row["timestamp"]
        energy = float(row["energy_kwh"])
        voltage = float(row["voltage_v"])
        current = float(row["current_a"])

        anomaly = []

        # Check electricity consumption
        if energy > 2.0:
            anomaly.append("High Energy Consumption")

        # Check voltage
        if voltage < 200 or voltage > 250:
            anomaly.append("Abnormal Voltage")

        # Check current
        if current > 15:
            anomaly.append("High Current")

        print("\nMeter:", meter)
        print("Time:", time)

        if anomaly:
            print("STATUS: ABNORMAL")
            for issue in anomaly:
                print("ALERT:", issue)
        else:
            print("STATUS: NORMAL")

print("\nDETECTION PROCESS COMPLETED!")
