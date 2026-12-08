import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

print("CHECKPOINT 1: Imports successful", flush=True)

# Paths
DATA_PATH = Path("data/mental_tiredness_score_prediction_dataset.csv")
MODEL_PATH = Path("models/mental_tiredness_model.pkl")
OUTPUT_PATH = Path("monitoring/synthetic_prediction_logs.csv")

np.random.seed(42)

# Load reference data and model
reference = pd.read_csv(DATA_PATH)

print("CHECKPOINT 2: Dataset loaded", flush=True)

model = joblib.load(MODEL_PATH)

print("CHECKPOINT 3: Model loaded", flush=True)

numeric_features = [
    "number_of_decisions_made",
    "context_switch_count",
    "notifications_received",
    "screen_time_min",
    "deep_work_min",
    "task_complexity_avg",
    "caffeine_mg",
    "break_frequency",
    "sleep_hours",
    "deep_sleep_pct",
    "hydration_l",
    "noise_level_db",
    "temperature_c",
    "workload_score",
]

categorical_features = [
    "mood",
    "work_type",
    "work_environment",
]

features = numeric_features + categorical_features

# Sample 200 records from the reference dataset
synthetic = reference[features].sample(
    n=200,
    replace=False,
    random_state=42
).reset_index(drop=True)

print("CHECKPOINT 4: Sampling successful", flush=True)

# Introduce controlled distribution shifts
shifts = {
    "context_switch_count": 1.25,
    "notifications_received": 1.20,
    "deep_work_min": 0.80,
    "sleep_hours": 0.85,
    "workload_score": 1.20,
}

print("CHECKPOINT 5: Distribution shifts completed", flush=True)

for column, factor in shifts.items():
    synthetic[column] = synthetic[column] * factor

    lower = reference[column].quantile(0.01)
    upper = reference[column].quantile(0.99)

    synthetic[column] = synthetic[column].clip(lower, upper)

# Generate predictions using the actual trained model
predictions = model.predict(synthetic[features])

print("CHECKPOINT 6: Predictions completed", flush=True)

# Build separate synthetic monitoring logs
logs = synthetic.copy()
logs["predicted_mental_tiredness_score"] = predictions
now = datetime.now(ZoneInfo("Asia/Kolkata"))

logs["timestamp"] = [
    (now - timedelta(minutes=199 - i)).isoformat()
    for i in range(200)
]

print("CHECKPOINT 7: Timestamps generated", flush=True)

logs["record_source"] = "SYNTHETIC_TEST"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
logs.to_csv(OUTPUT_PATH, index=False)

print("CHECKPOINT 8: CSV saved", flush=True)

print("Synthetic records generated:", len(logs))
print("Output:", OUTPUT_PATH)
print("Source:", logs["record_source"].unique())
print(logs.head())
