
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Paths
DATA_PATH = Path("data/mental_tiredness_score_prediction_dataset.csv")
MODEL_PATH = Path("models/mental_tiredness_model.pkl")
REPORT_PATH = Path("reports/performance_report.json")
ALERT_PATH = Path("reports/performance_alerts.json")

TARGET = "mental_tiredness_score"

# Load data and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Reproduce a held-out benchmark split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Evaluate model
predictions = model.predict(X_test)

current_metrics = {
    "MAE": float(mean_absolute_error(y_test, predictions)),
    "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
    "R2": float(r2_score(y_test, predictions))
}

# Previously recorded model benchmark
baseline_metrics = {
    "MAE": 4.660557603216733,
    "RMSE": 5.857741011770841,
    "R2": 0.769747205281263
}

# Compare performance
comparison = {}

for metric in baseline_metrics:
    baseline = baseline_metrics[metric]
    current = current_metrics[metric]

    if metric == "R2":
        change = current - baseline
        degraded = change < -0.02
    else:
        change = current - baseline
        degraded = change > baseline * 0.05

    comparison[metric] = {
        "baseline": baseline,
        "current": current,
        "change": float(change),
        "degraded": bool(degraded)
    }

# Generate alerts
alerts = [
    {
        "metric": metric,
        "baseline": values["baseline"],
        "current": values["current"],
        "change": values["change"]
    }
    for metric, values in comparison.items()
    if values["degraded"]
]

# Save reports
Path("reports").mkdir(exist_ok=True)

report = {
    "evaluation_type": "held_out_benchmark",
    "test_records": len(X_test),
    "baseline_metrics": baseline_metrics,
    "current_metrics": current_metrics,
    "comparison": comparison,
    "status": "DEGRADED" if alerts else "HEALTHY"
}

with open(REPORT_PATH, "w") as f:
    json.dump(report, f, indent=4)

with open(ALERT_PATH, "w") as f:
    json.dump({
        "alert_count": len(alerts),
        "alerts": alerts
    }, f, indent=4)

# Display results
print("\nMODEL PERFORMANCE MONITORING")
print("=" * 45)

for metric, values in comparison.items():
    print(
        f"{metric}: Baseline={values['baseline']:.4f} | "
        f"Current={values['current']:.4f} | "
        f"Degraded={values['degraded']}"
    )

print("\nStatus:", report["status"])
print("Alerts:", len(alerts))
print("Report:", REPORT_PATH)
print("Alerts file:", ALERT_PATH)
