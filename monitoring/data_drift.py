
from pathlib import Path
import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

BASE_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = (
    BASE_DIR / "data" / "mental_tiredness_score_prediction_dataset.csv"
)
CURRENT_PATH = BASE_DIR / "monitoring" / "prediction_logs.csv"
REPORT_PATH = BASE_DIR / "reports" / "data_drift.html"

FEATURES = [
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
    "mood",
    "work_type",
    "work_environment",
]

def main():
    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)

    reference = reference[FEATURES].dropna()
    current = current[FEATURES].dropna()

    print("Reference records:", len(reference))
    print("Valid production records:", len(current))

    if len(current) < 100:
        print("Insufficient production records. Minimum required: 100.")
        return

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(
        reference_data=reference,
        current_data=current
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORT_PATH))

    print("Data drift report generated:", REPORT_PATH)


if __name__ == "__main__":
    main()
