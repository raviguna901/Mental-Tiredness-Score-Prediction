import gradio as gr
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime
from datetime import datetime, timezone
import os

model = joblib.load(Path(__file__).parent / "model.pkl")

# ==========================================
# PREDICTION LOGGING
# ==========================================

LOG_DIR = Path(
    os.getenv(
        "MINDMETRIC_LOG_DIR",
        str(Path(__file__).parent / "monitoring")
    )
)

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "prediction_logs.csv"


def log_prediction(data, prediction):

    try:
        record = data.copy()

        record["predicted_score"] = prediction
        record["timestamp"] = datetime.now(
            timezone.utc
        ).isoformat()

        record.to_csv(
            LOG_FILE,
            mode="a",
            header=not LOG_FILE.exists(),
            index=False
        )

    except Exception as error:
        print(f"Prediction logging failed: {error}")

FEATURES = [
    "number_of_decisions_made",
    "context_switch_count",
    "notifications_received",
    "screen_time_min",
    "deep_work_min",
    "task_complexity_avg",
    "caffeine_mg",
    "sleep_hours",
    "deep_sleep_pct",
    "hydration_l",
    "break_frequency",
    "noise_level_db",
    "temperature_c",
    "workload_score",
    "mood",
    "work_type",
    "work_environment"
]

def predict(*values):
    data = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(data)[0])

    return round(prediction, 2)

inputs = [
    gr.Number(label="Number of decisions made", value=120),
    gr.Number(label="Context switch count", value=8),
    gr.Number(label="Notifications received", value=65),
    gr.Number(label="Screen time (minutes)", value=302),
    gr.Number(label="Deep work (minutes)", value=94.8),
    gr.Number(label="Task complexity average", value=5.5),
    gr.Number(label="Caffeine (mg)", value=129),
    gr.Number(label="Sleep hours", value=6.9),
    gr.Number(label="Deep sleep (%)", value=18.98),
    gr.Number(label="Hydration (litres)", value=1.89),
    gr.Number(label="Break frequency", value=4),
    gr.Number(label="Noise level (dB)", value=47.9),
    gr.Number(label="Temperature (°C)", value=23),
    gr.Number(label="Workload score", value=5.7),
    gr.Textbox(label="Mood", value="Happy"),
    gr.Textbox(label="Work type", value="Manual"),
    gr.Textbox(label="Work environment", value="Moderate Noise")
]

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=gr.Number(label="Predicted Mental Tiredness Score"),
    title="MindMetric – Mental Tiredness Prediction",
    description="Predict mental tiredness using your daily work habits, sleep, workload and environment.",
    submit_btn="Predict Mental Tiredness"
)

if __name__ == "__main__":
    demo.launch()
