
import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from ml_detection import detect_ml_anomalies


# ==================================================
# STAGE 1 - PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="RAMA GRID | Smart Electricity Monitoring",
    page_icon="⚡",
    layout="wide"
)

st_autorefresh(
    interval=5000,
    key="rama_grid_refresh"
)

DATA_FILE = "data/electricity_readings.csv"
LIVE_FILE = "data/live_readings.csv"

REQUIRED_COLUMNS = [
    "meter_id",
    "timestamp",
    "energy_kwh",
    "voltage_v",
    "current_a"
]

st.title("⚡ RAMA GRID")
st.subheader("Intelligent Electricity Monitoring System")

st.caption(
    "Real-Time Electricity Monitoring | "
    "Anomaly Detection | Machine Learning | Meter Risk Assessment"
)


# ==================================================
# STAGE 2 - LOAD ORIGINAL AND LIVE DATA
# ==================================================

try:
    original_df = pd.read_csv(DATA_FILE)

    if os.path.exists(LIVE_FILE):
        live_df = pd.read_csv(LIVE_FILE)

        full_df = pd.concat(
            [original_df, live_df],
            ignore_index=True
        )
    else:
        full_df = original_df.copy()

except FileNotFoundError:
    st.error("Electricity data file not found. Check your data folder.")
    st.stop()

except Exception as e:
    st.error(f"Unable to load electricity data: {e}")
    st.stop()


missing = [
    column for column in REQUIRED_COLUMNS
    if column not in full_df.columns
]

if missing:
    st.error(f"Missing CSV columns: {missing}")
    st.stop()


# Convert numeric columns

for column in ["energy_kwh", "voltage_v", "current_a"]:
    full_df[column] = pd.to_numeric(
        full_df[column],
        errors="coerce"
    )


# Convert timestamp

full_df["timestamp"] = pd.to_datetime(
    full_df["timestamp"],
    errors="coerce"
)


# Remove invalid readings

full_df = full_df.dropna(
    subset=REQUIRED_COLUMNS
).copy()

if full_df.empty:
    st.error("No valid electricity readings available.")
    st.stop()


full_df = full_df.sort_values(
    ["meter_id", "timestamp"]
).reset_index(drop=True)


# ==================================================
# STAGE 3 - MACHINE LEARNING DETECTION
# ==================================================

try:
    full_df = detect_ml_anomalies(full_df)

except Exception as e:
    st.error(f"Machine Learning detection failed: {e}")
    st.stop()


# ==================================================
# STAGE 4 - LIVE SYSTEM STATUS
# ==================================================

live_count = 0

if os.path.exists(LIVE_FILE):
    try:
        live_count = len(pd.read_csv(LIVE_FILE))
    except Exception:
        live_count = 0


st.divider()
st.subheader("🟢 Live System Status")

status1, status2, status3 = st.columns(3)

status1.metric("Total Readings", len(full_df))
status2.metric("Live Readings", live_count)
status3.metric("Refresh Interval", "5 Seconds")

st.caption(
    f"Last dashboard update: "
    f"{datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
)


# ==================================================
# STAGE 5 - ADJUSTABLE DETECTION SETTINGS
# ==================================================

st.sidebar.title("⚙️ Detection Settings")

voltage_min = st.sidebar.number_input(
    "Minimum Voltage (V)",
    min_value=100,
    max_value=240,
    value=200
)

voltage_max = st.sidebar.number_input(
    "Maximum Voltage (V)",
    min_value=220,
    max_value=300,
    value=250
)

current_limit = st.sidebar.number_input(
    "Maximum Current (A)",
    min_value=5,
    max_value=100,
    value=15
)

energy_multiplier = st.sidebar.slider(
    "Energy Anomaly Multiplier",
    min_value=1.5,
    max_value=6.0,
    value=3.0,
    step=0.5
)

if voltage_min >= voltage_max:
    st.sidebar.error(
        "Minimum voltage must be lower than maximum voltage."
    )
    st.stop()


# ==================================================
# STAGE 6 - ENERGY BASELINE
# ==================================================

full_df["energy_baseline"] = (
    full_df.groupby("meter_id")["energy_kwh"]
    .transform("median")
)

full_df["energy_limit"] = (
    full_df["energy_baseline"] * energy_multiplier
)


# ==================================================
# STAGE 7 - SUDDEN USAGE SPIKE DETECTION
# ==================================================

full_df["previous_energy"] = (
    full_df.groupby("meter_id")["energy_kwh"]
    .shift(1)
)

full_df["usage_spike"] = (
    full_df["previous_energy"].notna()
    & (
        full_df["energy_kwh"]
        > full_df["previous_energy"] * 3
    )
)


# ==================================================
# STAGE 8 - RULE-BASED ANOMALY DETECTION
# ==================================================

full_df["anomaly_reason"] = ""

full_df.loc[
    full_df["energy_kwh"] > full_df["energy_limit"],
    "anomaly_reason"
] += "Unusual Energy Consumption; "

full_df.loc[
    (full_df["voltage_v"] < voltage_min)
    | (full_df["voltage_v"] > voltage_max),
    "anomaly_reason"
] += "Abnormal Voltage; "

full_df.loc[
    full_df["current_a"] > current_limit,
    "anomaly_reason"
] += "High Current; "

full_df.loc[
    full_df["usage_spike"],
    "anomaly_reason"
] += "Sudden Usage Spike; "


full_df["status"] = "NORMAL"

full_df.loc[
    full_df["anomaly_reason"] != "",
    "status"
] = "ABNORMAL"


# ==================================================
# STAGE 9 - SEVERITY CLASSIFICATION
# ==================================================

full_df["severity"] = "NORMAL"

full_df.loc[
    full_df["anomaly_reason"].str.contains(
        "Sudden Usage Spike|Unusual Energy Consumption",
        regex=True
    ),
    "severity"
] = "HIGH"

full_df.loc[
    full_df["anomaly_reason"].str.contains(
        "Abnormal Voltage|High Current",
        regex=True
    ),
    "severity"
] = "CRITICAL"


# ==================================================
# STAGE 10 - COMBINED ANOMALY DETECTION
# ==================================================

full_df["combined_status"] = "Normal"

full_df.loc[
    (full_df["severity"] != "NORMAL")
    & (full_df["ml_status"] == "ML Anomaly"),
    "combined_status"
] = "CONFIRMED BY BOTH SYSTEMS"

full_df.loc[
    (full_df["severity"] != "NORMAL")
    & (full_df["ml_status"] == "Normal"),
    "combined_status"
] = "RULE-BASED ALERT"

full_df.loc[
    (full_df["severity"] == "NORMAL")
    & (full_df["ml_status"] == "ML Anomaly"),
    "combined_status"
] = "ML-ONLY ALERT"


# ==================================================
# STAGE 11 - NEW ANOMALY NOTIFICATIONS
# ==================================================

current_alerts = full_df[
    full_df["status"] == "ABNORMAL"
]


def make_alert_key(row):
    return (
        str(row["meter_id"]),
        str(row["timestamp"]),
        float(row["energy_kwh"]),
        float(row["voltage_v"]),
        float(row["current_a"])
    )


if "seen_alerts" not in st.session_state:

    st.session_state.seen_alerts = {
        make_alert_key(row)
        for _, row in current_alerts.iterrows()
    }

else:

    for _, row in current_alerts.iterrows():

        alert_key = make_alert_key(row)

        if alert_key not in st.session_state.seen_alerts:

            st.toast(
                f"New {row['severity']} alert! "
                f"Meter: {row['meter_id']} | "
                f"{row['anomaly_reason']}",
                icon="⚡"
            )

            st.session_state.seen_alerts.add(alert_key)


# ==================================================
# STAGE 12 - METER SELECTION
# ==================================================

st.divider()
st.subheader("🔌 Meter Monitoring")

meters = ["All Meters"] + sorted(
    full_df["meter_id"].unique().tolist()
)

selected_meter = st.selectbox(
    "Select Electricity Meter",
    meters
)

if selected_meter == "All Meters":
    df = full_df.copy()
else:
    df = full_df[
        full_df["meter_id"] == selected_meter
    ].copy()

if df.empty:
    st.warning("No readings available for this meter.")
    st.stop()


# ==================================================
# STAGE 13 - ELECTRICITY OVERVIEW
# ==================================================

st.divider()
st.subheader("📊 Electricity Overview")

total = len(df)

normal = len(
    df[df["status"] == "NORMAL"]
)

abnormal = len(
    df[df["status"] == "ABNORMAL"]
)

consumption = df["energy_kwh"].sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Readings", total)
c2.metric("Normal Readings", normal)
c3.metric("Abnormal Readings", abnormal)
c4.metric("Total Consumption", f"{consumption:.2f} kWh")


# ==================================================
# STAGE 14 - CONSUMPTION TREND
# ==================================================

st.divider()
st.subheader("📈 Electricity Consumption Trend")

fig = px.scatter(
    df,
    x="timestamp",
    y="energy_kwh",
    color="status",
    hover_data=[
        "meter_id",
        "voltage_v",
        "current_a",
        "anomaly_reason"
    ],
    title="Electricity Consumption Monitoring"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ==================================================
# STAGE 15 - PEAK CONSUMPTION ANALYSIS
# ==================================================

st.divider()
st.subheader("⚡ Peak Consumption Analysis")

peak_reading = df.loc[
    df["energy_kwh"].idxmax()
]

p1, p2, p3 = st.columns(3)

p1.metric(
    "Highest Consumption",
    f"{peak_reading['energy_kwh']:.2f} kWh"
)

p2.metric(
    "Peak Meter",
    str(peak_reading["meter_id"])
)

p3.metric(
    "Peak Reading Time",
    peak_reading["timestamp"].strftime(
        "%d-%m-%Y %H:%M:%S"
    )
)


# ==================================================
# STAGE 16 - SEVERITY SUMMARY
# ==================================================

st.divider()
st.subheader("⚠️ Severity Summary")

critical = len(
    df[df["severity"] == "CRITICAL"]
)

high = len(
    df[df["severity"] == "HIGH"]
)

normal_count = len(
    df[df["severity"] == "NORMAL"]
)

s1, s2, s3 = st.columns(3)

s1.metric("Critical Alerts", critical)
s2.metric("High Alerts", high)
s3.metric("Normal Readings", normal_count)


# ==================================================
# STAGE 17 - ANOMALY DISTRIBUTION
# ==================================================

st.divider()
st.subheader("📊 Anomaly Distribution")

if abnormal > 0:

    reason_counts = {
        "Unusual Energy": int(
            df["anomaly_reason"].str.contains(
                "Unusual Energy Consumption"
            ).sum()
        ),
        "Abnormal Voltage": int(
            df["anomaly_reason"].str.contains(
                "Abnormal Voltage"
            ).sum()
        ),
        "High Current": int(
            df["anomaly_reason"].str.contains(
                "High Current"
            ).sum()
        ),
        "Usage Spike": int(
            df["anomaly_reason"].str.contains(
                "Sudden Usage Spike"
            ).sum()
        )
    }

    reason_df = pd.DataFrame({
        "Anomaly Type": list(reason_counts.keys()),
        "Count": list(reason_counts.values())
    })

    reason_df = reason_df[
        reason_df["Count"] > 0
    ]

    fig_reason = px.bar(
        reason_df,
        x="Anomaly Type",
        y="Count",
        color="Anomaly Type",
        title="Detected Anomaly Categories"
    )

    st.plotly_chart(
        fig_reason,
        use_container_width=True
    )

else:
    st.success("No anomalies detected.")


# ==================================================
# STAGE 18 - INSTANT ALERT NOTIFICATIONS
# ==================================================

st.divider()
st.subheader("🔔 Instant Alert Notifications")

latest_alerts = df[
    df["status"] == "ABNORMAL"
].sort_values(
    "timestamp",
    ascending=False
).head(5)

if not latest_alerts.empty:

    for _, alert in latest_alerts.iterrows():

        message = (
            f"Meter: {alert['meter_id']} | "
            f"Time: {alert['timestamp']} | "
            f"Reason: {alert['anomaly_reason']}"
        )

        if alert["severity"] == "CRITICAL":
            st.error("🚨 CRITICAL ALERT | " + message)
        else:
            st.warning("⚠️ HIGH ALERT | " + message)

else:
    st.success("No abnormal readings detected.")


# ==================================================
# STAGE 19 - ANOMALY ALERT TABLE
# ==================================================

st.divider()
st.subheader("🚨 Complete Anomaly Alerts")

alerts = df[
    df["status"] == "ABNORMAL"
].copy()

display_columns = [
    "meter_id",
    "timestamp",
    "energy_kwh",
    "voltage_v",
    "current_a",
    "anomaly_reason",
    "severity"
]

display_alerts = alerts[display_columns]

if not alerts.empty:

    st.warning(
        f"{len(alerts)} abnormal readings detected!"
    )

    st.dataframe(
        display_alerts,
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("All selected readings are normal.")


# ==================================================
# STAGE 20 - METER HEALTH MONITORING
# ==================================================

st.divider()
st.subheader("🩺 Meter Health Monitoring")

meter_health = full_df.groupby("meter_id").agg(
    total_readings=("energy_kwh", "count"),
    abnormal_readings=(
        "status",
        lambda x: (x == "ABNORMAL").sum()
    ),
    total_consumption=("energy_kwh", "sum")
).reset_index()

meter_health["monitoring_status"] = (
    meter_health["abnormal_readings"].apply(
        lambda x: "NEEDS INSPECTION" if x > 0 else "NORMAL"
    )
)

st.dataframe(
    meter_health,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# STAGE 21 - METER RISK ASSESSMENT
# ==================================================

st.divider()
st.subheader("🎯 Meter Risk Assessment")

meter_health["risk_score"] = (
    meter_health["abnormal_readings"]
    / meter_health["total_readings"] * 100
).round(0).astype(int)

meter_health["risk_level"] = (
    meter_health["risk_score"].apply(
        lambda x: (
            "HIGH RISK" if x > 60
            else "MEDIUM RISK" if x > 30
            else "LOW RISK"
        )
    )
)

st.caption(
    "Risk score is the percentage of abnormal readings. "
    "It is not a probability of electricity theft."
)

st.dataframe(
    meter_health[
        [
            "meter_id",
            "risk_score",
            "risk_level",
            "monitoring_status"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

fig_risk = px.bar(
    meter_health,
    x="meter_id",
    y="risk_score",
    color="risk_level",
    title="Meter-wise Risk Score",
    labels={
        "meter_id": "Electricity Meter",
        "risk_score": "Risk Score (%)"
    }
)

st.plotly_chart(
    fig_risk,
    use_container_width=True
)


# ==================================================
# STAGE 22 - LIVE METER CONNECTION STATUS
# ==================================================

st.divider()
st.subheader("📡 Live Meter Connection Status")

if os.path.exists(LIVE_FILE):

    try:
        live_status_df = pd.read_csv(LIVE_FILE)

        if not live_status_df.empty:

            live_status_df["timestamp"] = pd.to_datetime(
                live_status_df["timestamp"],
                errors="coerce"
            )

            latest_per_meter = (
                live_status_df
                .dropna(subset=["timestamp"])
                .sort_values("timestamp")
                .groupby("meter_id")
                .tail(1)
            )

            status_rows = []

            for meter in sorted(
                full_df["meter_id"].unique().tolist()
            ):

                meter_data = latest_per_meter[
                    latest_per_meter["meter_id"] == meter
                ]

                if meter_data.empty:

                    status_rows.append({
                        "Meter ID": meter,
                        "Connection": "OFFLINE",
                        "Latest Energy (kWh)": "-",
                        "Last Reading": "No readings"
                    })

                    continue

                latest = meter_data.iloc[0]

                age_seconds = (
                    pd.Timestamp.now() - latest["timestamp"]
                ).total_seconds()

                connection = (
                    "ONLINE" if 0 <= age_seconds <= 60
                    else "OFFLINE"
                )

                status_rows.append({
                    "Meter ID": meter,
                    "Connection": connection,
                    "Latest Energy (kWh)": latest["energy_kwh"],
                    "Last Reading": latest["timestamp"].strftime(
                        "%d-%m-%Y %H:%M:%S"
                    )
                })

            st.dataframe(
                pd.DataFrame(status_rows),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("Waiting for live readings...")

    except Exception as e:
        st.warning(
            f"Could not read live meter status: {e}"
        )

else:
    st.info("Live simulator has not started yet.")


# ==================================================
# STAGE 23 - METER COMPARISON
# ==================================================

st.divider()
st.subheader("📊 Meter Consumption Comparison")

meter_comparison = full_df.groupby("meter_id").agg(
    total_energy=("energy_kwh", "sum"),
    average_energy=("energy_kwh", "mean")
).reset_index()

fig_comparison = px.bar(
    meter_comparison,
    x="meter_id",
    y="total_energy",
    color="meter_id",
    title="Total Electricity Consumption by Meter",
    labels={
        "meter_id": "Meter",
        "total_energy": "Total Energy (kWh)"
    }
)

st.plotly_chart(
    fig_comparison,
    use_container_width=True
)

st.dataframe(
    meter_comparison,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# STAGE 24 - RECENT READINGS
# ==================================================

st.divider()
st.subheader("🕒 Latest Electricity Readings")

recent_readings = df.sort_values(
    "timestamp",
    ascending=False
).head(10)

st.dataframe(
    recent_readings[
        [
            "meter_id",
            "timestamp",
            "energy_kwh",
            "voltage_v",
            "current_a",
            "status",
            "severity"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# ==================================================
# STAGE 25 - DOWNLOADABLE REPORTS
# ==================================================

st.divider()
st.subheader("📥 Download Reports")

download1, download2 = st.columns(2)

with download1:

    st.download_button(
        label="Download Anomaly Report",
        data=display_alerts.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="RAMA_GRID_Anomaly_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

with download2:

    st.download_button(
        label="Download Complete Electricity Report",
        data=full_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="RAMA_GRID_Complete_Report.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==================================================
# STAGE 26 - MACHINE LEARNING REPORT
# ==================================================

st.divider()
st.header("🤖 Machine Learning Anomaly Detection")

ml_anomalies = full_df[
    full_df["ml_status"] == "ML Anomaly"
]

ml_normal = full_df[
    full_df["ml_status"] == "Normal"
]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "ML Anomalies",
        len(ml_anomalies)
    )

with col2:
    st.metric(
        "ML Normal Readings",
        len(ml_normal)
    )

with col3:

    total_ml = len(ml_anomalies) + len(ml_normal)

    ml_rate = (
        len(ml_anomalies) / total_ml * 100
        if total_ml > 0 else 0
    )

    st.metric(
        "ML Anomaly Rate",
        f"{ml_rate:.2f}%"
    )


st.subheader("Machine Learning Detected Unusual Readings")

if not ml_anomalies.empty:

    st.dataframe(
        ml_anomalies[
            [
                "meter_id",
                "timestamp",
                "energy_kwh",
                "voltage_v",
                "current_a",
                "ml_status"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("No ML anomalies detected.")


st.caption(
    "ML anomalies indicate unusual statistical patterns, "
    "not confirmed electricity theft."
)


# ==================================================
# STAGE 27 - COMBINED INTELLIGENCE REPORT
# ==================================================

st.divider()
st.header("🧠 RAMA GRID - Combined Intelligence")

both_alerts = full_df[
    full_df["combined_status"] == "CONFIRMED BY BOTH SYSTEMS"
]

rule_alerts = full_df[
    full_df["combined_status"] == "RULE-BASED ALERT"
]

ml_only_alerts = full_df[
    full_df["combined_status"] == "ML-ONLY ALERT"
]

normal_readings = full_df[
    full_df["combined_status"] == "Normal"
]

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Both Systems Alert",
        len(both_alerts)
    )

with col2:
    st.metric(
        "Rule-Based Alerts",
        len(rule_alerts)
    )

with col3:
    st.metric(
        "ML-Only Alerts",
        len(ml_only_alerts)
    )

with col4:
    st.metric(
        "Normal Readings",
        len(normal_readings)
    )


st.subheader("Combined Detection Results")

st.dataframe(
    full_df[
        [
            "meter_id",
            "timestamp",
            "energy_kwh",
            "voltage_v",
            "current_a",
            "severity",
            "ml_status",
            "combined_status"
        ]
    ].sort_values(
        "timestamp",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Combined alerts help prioritize unusual readings. "
    "They do not independently prove electricity theft."
)


# ==================================================
# STAGE 28 - COMBINED REPORT DOWNLOAD
# ==================================================

st.divider()
st.header("📥 Download Combined Intelligence Report")

combined_report = full_df[
    full_df["combined_status"] != "Normal"
].copy()

if not combined_report.empty:

    report_columns = [
        "meter_id",
        "timestamp",
        "energy_kwh",
        "voltage_v",
        "current_a",
        "severity",
        "ml_status",
        "combined_status"
    ]

    st.download_button(
        label="📥 Download Combined Anomaly Report",
        data=combined_report[
            report_columns
        ].to_csv(index=False).encode("utf-8"),
        file_name="RAMA_GRID_Combined_Report.csv",
        mime="text/csv"
    )

    st.success(
        f"{len(combined_report)} unusual readings "
        "included in the report."
    )

else:
    st.info("No unusual readings available for the report.")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "RAMA GRID | Intelligent Electricity Monitoring System | "
    "Machine Learning Integrated | Hackathon Prototype"
)

st.caption(
    "This prototype uses simulated electricity readings. "
    "Anomaly alerts indicate unusual patterns and do not prove theft."
)
