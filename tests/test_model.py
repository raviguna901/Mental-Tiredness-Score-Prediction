import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mental_tiredness_model.pkl"

def sample_input():
    return pd.DataFrame([{
        "number_of_decisions_made": 35,
        "context_switch_count": 20,
        "notifications_received": 40,
        "screen_time_min": 420,
        "deep_work_min": 180,
        "task_complexity_avg": 5.5,
        "caffeine_mg": 150,
        "break_frequency": 4,
        "sleep_hours": 7,
        "deep_sleep_pct": 20,
        "hydration_l": 2.5,
        "mood": "Neutral",
        "work_type": "Office",
        "work_environment": "Moderate Noise",
        "noise_level_db": 45,
        "temperature_c": 24,
        "workload_score": 6
    }])


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_model_loads():
    model = joblib.load(MODEL_PATH)
    assert "preprocessor" in model.named_steps
    assert "model" in model.named_steps


def test_model_has_17_features():
    model = joblib.load(MODEL_PATH)
    assert model.n_features_in_ == 17


def test_prediction_returns_valid_number():
    model = joblib.load(MODEL_PATH)
    prediction = model.predict(sample_input())

    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_model_accepts_valid_categories():
    model = joblib.load(MODEL_PATH)
    prediction = model.predict(sample_input())

    assert isinstance(prediction[0], (float, np.floating))
