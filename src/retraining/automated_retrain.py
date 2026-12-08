import json
import shutil
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

PRODUCTION_MODEL = MODEL_DIR / "mental_tiredness_model.pkl"
CANDIDATE_MODEL = MODEL_DIR / "candidate_model.pkl"
BACKUP_MODEL = MODEL_DIR / "mental_tiredness_model_backup.pkl"

REPORT_PATH = REPORT_DIR / "retraining_report.json"


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions))
    }


def main():

    print("\nMINDMETRIC AUTOMATED RETRAINING")
    print("=" * 45)

    if not PRODUCTION_MODEL.exists():
        raise FileNotFoundError(
            f"Production model not found: {PRODUCTION_MODEL}"
        )

    # Load parameters
    with open(BASE_DIR / "params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # Load training and test data
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

    # Load current production model
    production_model = joblib.load(PRODUCTION_MODEL)

    production_metrics = evaluate_model(
        production_model,
        X_test,
        y_test
    )

    print("\nCurrent Production Model:")
    print(production_metrics)

    # Identify feature types
    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    # Ridge pipeline
    ridge_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge())
    ])

    ridge_params = {
        "model__alpha": params["model"]["alpha_values"]
    }

    ridge_grid = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid=ridge_params,
        cv=params["model"]["cv"],
        scoring=params["model"]["scoring"],
        n_jobs=-1
    )

    # MLflow
    mlflow.set_tracking_uri(
        "sqlite:///mlflow_tracking.db"
    )

    mlflow.set_experiment("Mental-Tiredness-Ridge")

    with mlflow.start_run(
        run_name="Automated-Candidate-Retraining"
    ):

        # Train candidate
        ridge_grid.fit(X_train, y_train)

        candidate_model = ridge_grid.best_estimator_

        joblib.dump(
            candidate_model,
            CANDIDATE_MODEL
        )

        candidate_metrics = evaluate_model(
            candidate_model,
            X_test,
            y_test
        )

        best_alpha = ridge_grid.best_params_[
            "model__alpha"
        ]

        mlflow.log_param("best_alpha", best_alpha)
        mlflow.log_param("retraining_type", "automated_candidate")

        mlflow.log_metrics({
            "candidate_MAE": candidate_metrics["MAE"],
            "candidate_RMSE": candidate_metrics["RMSE"],
            "candidate_R2": candidate_metrics["R2"],
            "production_MAE": production_metrics["MAE"],
            "production_RMSE": production_metrics["RMSE"],
            "production_R2": production_metrics["R2"]
        })

        mlflow.sklearn.log_model(
            sk_model=candidate_model,
            name="candidate-ridge-model"
        )

        # Compare models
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

        # Save report
        report = {
            "best_alpha": float(best_alpha),
            "production_metrics": production_metrics,
            "candidate_metrics": candidate_metrics,
            "candidate_promoted": promoted,
            "decision": decision
        }

        REPORT_DIR.mkdir(exist_ok=True)

        with open(REPORT_PATH, "w") as file:
            json.dump(report, file, indent=4)

        print("\nCandidate Model:")
        print(candidate_metrics)

        print("\nRetraining Decision:")
        print(decision)

        print("\nReport saved:", REPORT_PATH)

        if promoted:
            print("Production model updated.")
            print("Previous model backup:", BACKUP_MODEL)
        else:
            print("Production model unchanged.")


if __name__ == "__main__":
    main()