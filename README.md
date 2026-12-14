# ⚡ RAMA GRID

## Intelligent Electricity Monitoring and Anomaly Detection System

RAMA GRID is a software-based hackathon prototype that analyses simulated electricity readings, identifies unusual patterns, and presents meter-level monitoring insights.

### Features
- Electricity consumption monitoring and trends
- Rule-based anomaly detection for energy, voltage, current, and sudden spikes
- Machine-learning anomaly detection using Isolation Forest
- Meter health and risk analysis
- Linear-regression energy forecast
- Downloadable CSV reports
- Automatic dashboard refresh

### Technology
Python, Streamlit, Pandas, NumPy, Plotly, and Scikit-learn.

### Run locally
Install dependencies:
```bash
python -m pip install -r requirements.txt
```
Run the simulator in one terminal (optional):
```bash
python live_simulator.py
```
Run the dashboard in another terminal:
```bash
python -m streamlit run dashboard.py
```

### Public deployment
Deploy `dashboard.py` using Streamlit Community Cloud. The `data/live_readings.csv` file is included as a simulated demo snapshot so the public app has data immediately. A public cloud app cannot read the CSV being written on your personal laptop. To receive genuinely new cloud readings, a hosted database or API must be connected.

### Important note
This prototype uses simulated readings. Anomaly alerts identify unusual patterns and do not independently prove electricity theft, equipment damage, or the cause of an electrical issue.
