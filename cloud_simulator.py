
import os
import random
import json
import urllib.request
from datetime import datetime, timezone

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SECRET_KEY"]

URL = SUPABASE_URL + "/rest/v1/electricity_readings"

readings = []

for meter in ["M001", "M002", "M003"]:
    energy = round(random.uniform(0.3, 2.5), 2)
    voltage = random.randint(215, 245)
    current = round(random.uniform(1.5, 10.0), 1)

    if random.random() < 0.15:
        anomaly = random.choice(["energy", "voltage", "current"])

        if anomaly == "energy":
            energy = round(random.uniform(5.0, 8.0), 2)
        elif anomaly == "voltage":
            voltage = random.randint(170, 195)
        else:
            current = round(random.uniform(16.0, 25.0), 1)

    readings.append({
        "meter_id": meter,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "energy_kwh": energy,
        "voltage_v": voltage,
        "current_a": current
    })

data = json.dumps(readings).encode("utf-8")

request = urllib.request.Request(
    URL,
    data=data,
    headers={
        "apikey": SUPABASE_KEY,
        "Authorization": "Bearer " + SUPABASE_KEY,
        "Content-Type": "application/json",
        "Prefer": "return=minimal"
    },
    method="POST"
)

try:
    with urllib.request.urlopen(request, timeout=30) as response:
        print("RAMA GRID CLOUD SIMULATOR")
        print("Upload successful!")
        print("Meters uploaded:", len(readings))
        print("HTTP status:", response.status)

except Exception as error:
    print("UPLOAD FAILED:", error)
    raise

