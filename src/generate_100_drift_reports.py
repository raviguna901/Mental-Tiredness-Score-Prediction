from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_PATH = ROOT / "data" / "mental_tiredness_score_prediction_dataset.csv"
REPORT_DIR = ROOT / "reports" / "drift_reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = [
    "mood",
    "work_type",
    "work_environment",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

reference = pd.read_csv(REFERENCE_PATH)
reference = reference[FEATURES].dropna()

rng = np.random.default_rng(42)
summary_rows = []

def generate_batch(reference, batch_id):
    batch = reference.sample(
        n=500,
        replace=True,
        random_state=batch_id,
    ).copy()

    # Create varying levels of simulated distribution change
    drift_strength = (batch_id % 10 + 1) / 10

    numeric_feature = NUMERIC_FEATURES[batch_id % len(NUMERIC_FEATURES)]

    std = reference[numeric_feature].std()

    batch[numeric_feature] += rng.normal(
        loc=drift_strength * std,
        scale=0.15 * std,
        size=len(batch),
    )

    categorical_feature = CATEGORICAL_FEATURES[
        batch_id % len(CATEGORICAL_FEATURES)
    ]

    categories = reference[categorical_feature].dropna().unique()

    if len(categories) > 1:
        replace_count = int(len(batch) * drift_strength * 0.4)

        batch.loc[
            batch.index[:replace_count],
            categorical_feature,
        ] = categories[-1]

    return batch


def calculate_drift(reference, current):
    results = []

    for feature in NUMERIC_FEATURES:
        ref = reference[feature].dropna()
        cur = current[feature].dropna()

        statistic, p_value = ks_2samp(ref, cur)

        results.append({
            "feature": feature,
            "feature_type": "numerical",
            "method": "KS Test",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "effect_size": float(statistic),
            "drift_detected": bool(p_value < 0.05),
        })

    for feature in CATEGORICAL_FEATURES:
        ref = reference[feature].astype(str)
        cur = current[feature].astype(str)

        table = pd.crosstab(
            pd.concat([
                pd.Series(["Reference"] * len(ref)),
                pd.Series(["Current"] * len(cur)),
            ], ignore_index=True),
            pd.concat([ref, cur], ignore_index=True),
        )

        if table.shape[1] < 2:
            results.append({
                "feature": feature,
                "feature_type": "categorical",
                "method": "Chi-square Test",
                "statistic": None,
                "p_value": None,
                "effect_size": None,
                "drift_detected": False,
            })
            continue

        statistic, p_value, _, _ = chi2_contingency(table)

        n = table.to_numpy().sum()
        min_dim = min(table.shape[0] - 1, table.shape[1] - 1)

        effect_size = np.sqrt(statistic / (n * min_dim))

        results.append({
            "feature": feature,
            "feature_type": "categorical",
            "method": "Chi-square Test",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "effect_size": float(effect_size),
            "drift_detected": bool(p_value < 0.05),
        })

    return results


for batch_id in range(1, 101):
    current = generate_batch(reference, batch_id)

    results = calculate_drift(reference, current)

    drifted_features = [
        r["feature"] for r in results if r["drift_detected"]
    ]

    report = {
        "report_id": batch_id,
        "batch_id": f"BATCH_{batch_id:03d}",
        "report_type": "SIMULATED",
        "reference_records": len(reference),
        "current_records": len(current),
        "features_tested": len(FEATURES),
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "overall_status": (
            "DRIFT DETECTED"
            if drifted_features
            else "STABLE"
        ),
        "results": results,
    }

    report_path = REPORT_DIR / f"drift_report_{batch_id:03d}.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    summary_rows.append({
        "report_id": batch_id,
        "batch_id": report["batch_id"],
        "report_type": "SIMULATED",
        "features_tested": len(FEATURES),
        "drifted_features": len(drifted_features),
        "status": report["overall_status"],
    })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    ROOT / "reports" / "drift_summary_100.csv",
    index=False,
)

print("100 drift reports generated successfully.")
print(f"Reports saved in: {REPORT_DIR}")
print(summary_df["status"].value_counts())