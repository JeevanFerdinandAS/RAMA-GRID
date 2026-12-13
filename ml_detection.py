
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_ml_anomalies(df):
    """
    Detect unusual electricity readings using Isolation Forest.
    ML results are additional indicators, not proof of electricity theft.
    """

    result = df.copy()

    features = ["energy_kwh", "voltage_v", "current_a"]

    # Check whether the required columns exist
    missing_columns = [col for col in features if col not in result.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Convert feature columns into numeric values
    for col in features:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    # Prepare the readings for machine learning
    model_data = result[features].copy()

    # Replace missing values with the column median
    model_data = model_data.fillna(model_data.median())

    # Need enough readings to train the model
    if len(model_data) < 10:
        result["ml_status"] = "Insufficient data"
        result["ml_anomaly_score"] = None
        return result

    # Train the Isolation Forest model
    model = IsolationForest(
        n_estimators=100,
        contamination=0.08,
        random_state=42
    )

    predictions = model.fit_predict(model_data)

    # Lower scores indicate more unusual readings
    scores = model.decision_function(model_data)

    # Add machine learning results
    result["ml_status"] = [
        "ANOMALY" if prediction == -1 else "NORMAL"
        for prediction in predictions
    ]

    result["ml_anomaly_score"] = scores.round(4)

    return result


if __name__ == "__main__":
    print("RAMA GRID - MACHINE LEARNING DETECTION")
    print("-------------------------------------")

    try:
        data = pd.read_csv("data/electricity_readings.csv")
        results = detect_ml_anomalies(data)

        print(results[
            [
                "meter_id",
                "energy_kwh",
                "voltage_v",
                "current_a",
                "ml_status",
                "ml_anomaly_score"
            ]
        ].to_string(index=False))

        print("\nMachine learning detection completed!")

    except Exception as error:
        print("Error:", error)
