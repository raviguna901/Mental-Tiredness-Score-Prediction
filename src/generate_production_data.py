from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "mental_tiredness_score_prediction_dataset.csv"
MODEL_PATH = ROOT / "models" / "mental_tiredness_model.pkl"
OUTPUT_PATH = ROOT / "monitoring" / "simulated_production_data.csv"

df = pd.read_csv(DATA_PATH)

TARGET = "mental_tiredness_score"

X = df.drop(columns=[TARGET]).copy()

# Generate 1,000 simulated incoming records
production = X.sample(
    n=1000,
    replace=True,
    random_state=42
).reset_index(drop=True)

# Simulate feature drift intentionally for demo
rng = np.random.default_rng(42)

production["workload_score"] += rng.normal(
    10, 5, 1000
)

production["screen_time_min"] += rng.normal(
    30, 15, 1000
)

production["sleep_hours"] -= rng.normal(
    0.5, 0.2, 1000
)

# Keep values within realistic dataset ranges
for col in X.select_dtypes(include=np.number).columns:
    production[col] = production[col].clip(
        lower=X[col].min(),
        upper=X[col].max()
    )

# Add timestamps
production["timestamp"] = [
    datetime.now() - timedelta(minutes=i)
    for i in range(1000)
]

# Mark these records as synthetic
production["data_source"] = "SIMULATED"

# Generate predictions if model is available
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)

    features = production[X.columns]

    production["predicted_score"] = model.predict(features)

OUTPUT_PATH.parent.mkdir(exist_ok=True)

production.to_csv(OUTPUT_PATH, index=False)

print("Generated 1000 simulated production records.")
print(f"Saved to: {OUTPUT_PATH}")
print(production.shape)