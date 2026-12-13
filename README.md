
# ⚡ RAMA GRID
## Intelligent Electricity Monitoring and Anomaly Detection System

RAMA GRID is a software-based electricity monitoring system designed to identify unusual electricity consumption patterns and detect possible electrical anomalies.

### Main Features

- Real-time electricity monitoring
- Automatic data refresh
- Electricity consumption analysis
- Abnormal voltage detection
- High current detection
- Unusual energy consumption detection
- Sudden usage spike detection
- Machine Learning anomaly detection using Isolation Forest
- Meter health and risk assessment
- Alert notifications
- Downloadable CSV reports

### Technologies Used

- Python
- Streamlit
- Pandas
- Plotly
- Scikit-learn
- Isolation Forest

### Project Structure

```text
RAMA-GRID/
│
├── data/
│   ├── electricity_readings.csv
│   └── live_readings.csv
│
├── reports/
├── models/
├── utils/
│
├── dashboard.py
├── detection.py
├── ml_detection.py
├── live_simulator.py
├── app.py
├── requirements.txt
└── README.md
```

### Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

### How to Run

Start the live simulator in one terminal:

```bash
python live_simulator.py
```

Start the dashboard in another terminal:

```bash
python -m streamlit run dashboard.py
```

Open the dashboard at:

http://localhost:8501

### Project Purpose

Our goal is to make electricity monitoring smarter by identifying unusual consumption patterns and providing useful alerts.

### Important Note

This is a hackathon prototype using simulated electricity readings. Anomaly alerts indicate unusual patterns and do not independently prove electricity theft or the cause of an electrical issue.

---

Developed as a hackathon project.
