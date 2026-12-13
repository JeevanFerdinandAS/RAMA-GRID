
import csv

print("================================")
print("       RAMA GRID")
print(" ELECTRICITY DATA READER")
print("================================")

file_path = "data/electricity_readings.csv"

with open(file_path, "r") as file:
    reader = csv.DictReader(file)

    print("\nELECTRICITY READINGS:\n")

    for row in reader:
        print(row["meter_id"], row["timestamp"],
              row["energy_kwh"], row["voltage_v"],
              row["current_a"])

print("\nDATA LOADED SUCCESSFULLY!")
