
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PRODUCTION_LOGS = BASE_DIR / "monitoring" / "prediction_logs.csv"

PRODUCTION_MODEL = BASE_DIR / "models" / "mental_tiredness_model.pkl"
CANDIDATE_MODEL = BASE_DIR / "models" / "candidate_model.pkl"
BACKUP_MODEL = BASE_DIR / "models" / "mental_tiredness_model_backup.pkl"

DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

DRIFT_REPORT = REPORT_DIR / "drift_summary.json"
RETRAIN_REPORT = REPORT_DIR / "retraining_report.json"
AUTOMATION_REPORT = REPORT_DIR / "automated_monitoring_report.json"
HISTORY_FILE = REPORT_DIR / "monitoring_history.jsonl"

MIN_RECORDS = 100


# =========================================================
# MODEL EVALUATION
# =========================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    return {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions))
    }


# =========================================================
# DRIFT MONITORING
# =========================================================

def run_drift_monitoring():

    print("\nSTEP 1: DRIFT MONITORING")
    print("=" * 45)

    if not PRODUCTION_LOGS.exists():
        print("Production logs not found.")
        return None

    logs = pd.read_csv(PRODUCTION_LOGS)

    if len(logs) < MIN_RECORDS:
        print(f"Production records: {len(logs)}")
        print(f"Minimum required: {MIN_RECORDS}")
        print("Monitoring cannot be evaluated.")
        return None

    result = subprocess.run(
        [sys.executable, "-m", "src.monitoring.monitor_drift"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:
        print("Drift monitoring failed:")
        print(result.stderr)
        return None

    if not DRIFT_REPORT.exists():
        print("Drift report not generated.")
        return None

    with open(DRIFT_REPORT, "r") as file:
        drift_data = json.load(file)

    return drift_data


# =========================================================
# AUTOMATED RETRAINING
# =========================================================

def retrain_and_compare():

    print("\nSTEP 2: CANDIDATE RETRAINING")
    print("=" * 45)

    if not PRODUCTION_MODEL.exists():
        raise FileNotFoundError("Production model not found.")

    with open(BASE_DIR / "params.yaml", "r") as file:
        params = yaml.safe_load(file)

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

    production_model = joblib.load(PRODUCTION_MODEL)

    production_metrics = evaluate_model(
        production_model,
        X_test,
        y_test
    )

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge())
    ])

    param_grid = {
        "model__alpha": params["model"]["alpha_values"]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=params["model"]["cv"],
        scoring=params["model"]["scoring"],
        n_jobs=-1
    )

    mlflow.set_tracking_uri(
        "sqlite:///mlflow_tracking.db"
    )

    mlflow.set_experiment("Mental-Tiredness-Ridge")

    with mlflow.start_run(
        run_name="Automated-Monitor-Retrain"
    ):

        grid_search.fit(X_train, y_train)

        candidate_model = grid_search.best_estimator_

        joblib.dump(candidate_model, CANDIDATE_MODEL)

        candidate_metrics = evaluate_model(
            candidate_model,
            X_test,
            y_test
        )

        best_alpha = grid_search.best_params_["model__alpha"]

        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_param("retraining_type", "automated_monitor")

        mlflow.log_metrics({
            "production_MAE": production_metrics["MAE"],
            "production_RMSE": production_metrics["RMSE"],
            "production_R2": production_metrics["R2"],
            "candidate_MAE": candidate_metrics["MAE"],
            "candidate_RMSE": candidate_metrics["RMSE"],
            "candidate_R2": candidate_metrics["R2"]
        })

        mlflow.sklearn.log_model(
            sk_model=candidate_model,
            name="automated-candidate-model"
        )

    print("\nProduction Metrics:")
    print(production_metrics)

    print("\nCandidate Metrics:")
    print(candidate_metrics)

    # Promote only if candidate RMSE is lower
    promoted = (
        candidate_metrics["RMSE"]
        < production_metrics["RMSE"]
    )

    if promoted:

        shutil.copy2(
            PRODUCTION_MODEL,
            BACKUP_MODEL
        )

        shutil.copy2(
            CANDIDATE_MODEL,
            PRODUCTION_MODEL
        )

        decision = "CANDIDATE_PROMOTED"

    else:

        decision = "PRODUCTION_MODEL_RETAINED"

    report = {
        "timestamp": datetime.now().isoformat(),
        "best_alpha": float(best_alpha),
        "production_metrics": production_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_promoted": promoted,
        "decision": decision
    }

    with open(RETRAIN_REPORT, "w") as file:
        json.dump(report, file, indent=4)

    print("\nRetraining Decision:", decision)

    return report


# =========================================================
# AUTOMATED PIPELINE
# =========================================================

def main():

    REPORT_DIR.mkdir(exist_ok=True)
    (BASE_DIR / "models").mkdir(exist_ok=True)

    print("\nMINDMETRIC AUTOMATED MONITORING")
    print("=" * 50)

    drift_data = run_drift_monitoring()

    if drift_data is None:

        decision = "MONITORING_INSUFFICIENT_DATA"

        report = {
            "timestamp": datetime.now().isoformat(),
            "drift_status": "NOT_EVALUATED",
            "decision": decision,
            "retraining_triggered": False
        }

    else:

        features_tested = drift_data.get("features_tested", 0)
        drifted_features = drift_data.get("drifted_features", 0)

        if features_tested == 0:

            decision = "MONITORING_INSUFFICIENT_DATA"

            report = {
                "timestamp": datetime.now().isoformat(),
                "drift_status": "NOT_EVALUATED",
                "features_tested": features_tested,
                "drifted_features": drifted_features,
                "decision": decision,
                "retraining_triggered": False
            }

        elif drifted_features > 0:

            print("\nDRIFT DETECTED")
            print("Drifted features:", drifted_features)

            retraining_report = retrain_and_compare()

            report = {
                "timestamp": datetime.now().isoformat(),
                "drift_status": "DRIFT_DETECTED",
                "features_tested": features_tested,
                "drifted_features": drifted_features,
                "retraining_triggered": True,
                "retraining_decision": retraining_report["decision"],
                "production_metrics": retraining_report["production_metrics"],
                "candidate_metrics": retraining_report["candidate_metrics"]
            }

            decision = retraining_report["decision"]

        else:

            decision = "MODEL_RETRAINING_NOT_REQUIRED"

            report = {
                "timestamp": datetime.now().isoformat(),
                "drift_status": "NO_DRIFT",
                "features_tested": features_tested,
                "drifted_features": 0,
                "decision": decision,
                "retraining_triggered": False
            }

    report["decision"] = decision

    with open(AUTOMATION_REPORT, "w") as file:
        json.dump(report, file, indent=4)

    with open(HISTORY_FILE, "a") as file:
        file.write(json.dumps(report) + "\n")

    print("\nFINAL AUTOMATED DECISION")
    print("=" * 45)
    print("Drift Status:", report["drift_status"])
    print("Decision:", decision)
    print("Retraining Triggered:", report["retraining_triggered"])
    print("\nAutomation Report:", AUTOMATION_REPORT)
    print("Monitoring History:", HISTORY_FILE)


if __name__ == "__main__":
    main()
