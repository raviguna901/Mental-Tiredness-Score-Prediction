from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "mental_tiredness_score_prediction_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGET = "mental_tiredness_score"

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET]

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=5),
    "Lasso Regression": Lasso(alpha=0.01, max_iter=10000),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=150, random_state=42, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=150, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "SVR": SVR(),
}

results = []
trained_models = {}

for name, estimator in models.items():
    print(f"Training {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )

    cv_rmse = -cv_scores.mean()

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "Test_MAE": mean_absolute_error(y_test, predictions),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "Test_R2": r2_score(y_test, predictions),
    })

    trained_models[name] = pipeline

leaderboard = pd.DataFrame(results)
leaderboard = leaderboard.sort_values("CV_RMSE").reset_index(drop=True)
leaderboard.insert(0, "Rank", range(1, len(leaderboard) + 1))

champion_name = leaderboard.iloc[0]["Model"]
champion_model = trained_models[champion_name]

joblib.dump(champion_model, MODEL_DIR / "champion_model.pkl")

leaderboard.to_csv(
    REPORT_DIR / "model_leaderboard.csv",
    index=False,
)

champion_info = {
    "champion_model": champion_name,
    "selection_metric": "5-fold CV RMSE",
    "cv_rmse": float(leaderboard.iloc[0]["CV_RMSE"]),
    "test_mae": float(leaderboard.iloc[0]["Test_MAE"]),
    "test_rmse": float(leaderboard.iloc[0]["Test_RMSE"]),
    "test_r2": float(leaderboard.iloc[0]["Test_R2"]),
    "model_path": "models/champion_model.pkl",
    "status": "Evaluated - Not Deployed",
}

with open(REPORT_DIR / "champion_model_info.json", "w") as f:
    json.dump(champion_info, f, indent=4)

print("\nMODEL LEADERBOARD")
print(leaderboard.to_string(index=False))

print(f"\nChampion: {champion_name}")
print("Saved: models/champion_model.pkl")
print("Saved: reports/model_leaderboard.csv")
print("Saved: reports/champion_model_info.json")