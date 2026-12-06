
import json
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV


def main():

    # Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow_tracking.db")
    mlflow.set_experiment("Mental-Tiredness-Ridge")

    # Load parameters
    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    # Load training data
    X_train = pd.read_csv("data/processed/X_train.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").squeeze("columns")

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
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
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

    # Start MLflow run
    with mlflow.start_run(run_name="Ridge-GridSearch"):

        ridge_grid.fit(X_train, y_train)

        best_model = ridge_grid.best_estimator_
        best_alpha = ridge_grid.best_params_["model__alpha"]
        cv_rmse = -ridge_grid.best_score_

        # Log parameters
        mlflow.log_params({
            "model": "Ridge Regression",
            "best_alpha": best_alpha,
            "cv_folds": params["model"]["cv"],
            "scoring": params["model"]["scoring"],
            "test_size": params["data"]["test_size"],
            "random_state": params["data"]["random_state"]
        })

        # Log metrics
        mlflow.log_metric("cv_rmse", cv_rmse)

        # Save model
        Path("models").mkdir(exist_ok=True)
        joblib.dump(best_model, "models/dvc_ridge_model.pkl")

        # Save training metrics
        Path("reports").mkdir(exist_ok=True)

        training_results = {
            "best_alpha": float(best_alpha),
            "best_cv_rmse": float(cv_rmse)
        }

        with open("reports/train_metrics.json", "w") as file:
            json.dump(training_results, file, indent=4)

        # Log model and metrics artifact
        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="ridge-model"
        )

        mlflow.log_artifact("reports/train_metrics.json")

        print("Ridge training completed.")
        print("Best alpha:", best_alpha)
        print("CV RMSE:", cv_rmse)
        print("MLflow run ID:", mlflow.active_run().info.run_id)

    print("Model saved: models/dvc_ridge_model.pkl")


if __name__ == "__main__":
    main()
