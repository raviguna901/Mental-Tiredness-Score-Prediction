
import json
import joblib
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def main():

    # Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow_tracking.db")
    mlflow.set_experiment("Mental-Tiredness-Ridge")

    # Load model and test data
    model = joblib.load("models/dvc_ridge_model.pkl")

    X_test = pd.read_csv("data/processed/X_test.csv")
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze("columns")

    # Predictions
    predictions = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

    # Save metrics
    Path("reports").mkdir(exist_ok=True)

    with open("reports/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    # Log evaluation in MLflow
    with mlflow.start_run(run_name="Ridge-Evaluation"):

        mlflow.log_metrics(metrics)
        mlflow.set_tag("evaluation_type", "test_set")

        print("Evaluation logged to MLflow.")

    print("\nModel Evaluation Results")
    print("------------------------")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)


if __name__ == "__main__":
    main()
