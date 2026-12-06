# 🧠 MindMetric
### Mental Tiredness Score Prediction | End-to-End Machine Learning & MLOps

<p align="center"><b>From data exploration and model development to experiment tracking, containerization, automated testing, and CI/CD.</b></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
<img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn" />
<img src="https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue?logo=mlflow" />
<img src="https://img.shields.io/badge/DVC-Data%20Versioning-945DD6?logo=dvc" />
<img src="https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker" />
<img src="https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions" />
</p>

**MindMetric** is a machine-learning regression project that estimates a numerical mental tiredness score from behavioral, productivity, lifestyle, and environmental indicators. It demonstrates the complete ML workflow—not just training a model in a notebook—including preprocessing, model comparison, tuning, evaluation, application development, experiment tracking, dataset versioning, Docker packaging, automated tests, and CI/CD.

> **Disclaimer:** MindMetric is an experimental prediction application, not a medical or psychological diagnostic system. Predictions do not establish causes or diagnose health conditions.

## Project at a glance

| Component | Details |
|---|---|
| Problem | Supervised regression |
| Dataset | 15,000 records, 18 columns |
| Inputs | 17 features: 14 numerical and 3 categorical |
| Target | `mental_tiredness_score` |
| Split | 80% training / 20% testing; `random_state=42` |
| Preprocessing | `StandardScaler`, `OneHotEncoder`, `ColumnTransformer` |
| Model family | Ridge Regression |
| Evaluation | MAE, RMSE, R², cross-validation |
| Apps | Streamlit and Gradio |
| Experiment tracking | MLflow |
| Data versioning | DVC with Google Drive remote |
| Containerization | Docker |
| CI/CD | GitHub Actions + pytest |
| Image registry | Docker Hub |

## Architecture

```mermaid
flowchart TD
    A[Dataset: 15,000 records] --> B[EDA and data validation]
    B --> C[Preprocessing pipeline]
    C --> D[Train/test split]
    D --> E[Model comparison]
    E --> F[Hyperparameter tuning]
    F --> G[Selected Ridge pipeline]
    G --> H[Evaluation: MAE, RMSE, R²]
    H --> I[Serialized model artifact]
    E --> J[MLflow experiment tracking]
    G --> K[MLflow model registry]
    A --> L[DVC data versioning]
    I --> M[Streamlit app]
    I --> N[Gradio app]
    M --> O[Docker image]
    O --> P[Docker Hub]
    L --> Q[GitHub Actions CI/CD]
    I --> Q
    Q --> R[Automated model tests]
    R --> S[Build and publish container]
```

## Development journey

### Sprint 1 — Data understanding and preprocessing
- Inspected dataset shape, data types, feature distributions, target distribution, correlations, and feature/target relationships.
- Identified 14 numerical and 3 categorical input features.
- Applied `StandardScaler` to numerical columns and `OneHotEncoder` to categorical columns.
- Combined transformations with `ColumnTransformer` and configured `handle_unknown="ignore"` for unseen categories.
- Split 15,000 records into 12,000 training and 3,000 test records using an 80:20 split.

**Outcome:** A reusable preprocessing workflow that can be applied consistently during training and inference.

### Sprint 2 — Model building and comparison
Compared multiple regression algorithms:

| Model | Purpose |
|---|---|
| Linear Regression | Baseline model |
| Ridge Regression | L2 regularization |
| Lasso Regression | L1 regularization |
| Decision Tree Regressor | Non-linear decision rules |
| Random Forest Regressor | Tree-based ensemble |
| Gradient Boosting Regressor | Sequential boosting |
| Support Vector Regression | Kernel-based regression |
| XGBoost Regressor | Gradient-boosted trees |

Models were evaluated with **MAE, RMSE, and R²**. Preprocessing and model estimation were combined in Scikit-learn pipelines to maintain consistent transformations and reduce leakage risk.

### Sprint 3 — Optimization and final model
- Explored Ridge and Lasso regularization.
- Tuned Ridge alpha and experimented with Random Forest and XGBoost parameters.
- Compared optimized candidates using evaluation metrics and validation results.
- Selected a Ridge Regression pipeline for the prediction application.
- Serialized the fitted preprocessing-and-model pipeline using Joblib.

#### Reported model metrics

| Metric | Result |
|---|---:|
| MAE | **4.66** |
| RMSE | **5.86** |
| R² | **0.7697** |
| Cross-validation RMSE | **5.97** |

An MAE of 4.66 represents an average absolute prediction error of about 4.66 score units on the reported test evaluation. An R² of approximately 0.77 means the model explains about 77% of target variance in that evaluation set. These results are dataset-specific and do not guarantee real-world performance.

### Sprint 4 — Application development

**Streamlit application**
- Collects model inputs through an interactive UI.
- Loads the serialized pipeline and displays a predicted score.
- Includes session-scoped prediction history, visualizations, and model information.
- Serves as the application packaged by the root Dockerfile.

**Gradio application**
- Provides a separate prediction interface using the exported `model.pkl` artifact.
- Includes feature-contribution explanations to help interpret model behavior.

Feature contributions describe how the model responds to inputs; they are not proof of causation.

## Docker and Docker Hub

The Streamlit application is packaged in Docker with its dependencies, code, model artifacts, and required data. The container exposes port `8501` and starts the Streamlit application.

**Docker Hub image:** [raviguna901/mindmetric-app](https://hub.docker.com/r/raviguna901/mindmetric-app)

```bash
docker pull raviguna901/mindmetric-app:latest
docker run --rm -p 8501:8501 raviguna901/mindmetric-app:latest
```

Then open `http://localhost:8501`. The CI pipeline is configured to build images for `linux/amd64` and `linux/arm64`. Gradio is a separate application and is not the root Dockerfile entry point.

## MLOps components

### MLflow — experiment tracking and model management
- Logged model parameters and evaluation metrics for Ridge and XGBoost experiments.
- Compared experiment runs.
- Registered the selected Ridge model in the MLflow Model Registry.
- Created a `champion` alias as a consistent reference to a model version.
- Local tracking UI: `http://127.0.0.1:5001`.

The hosted application loads a serialized model artifact independently; it does not rely on the local MLflow server.

### DVC — dataset versioning
- Added dataset tracking and generated DVC metadata.
- Configured Google Drive as remote storage.
- Used DVC to keep dataset versioning separate from normal Git source tracking.
- Included data retrieval in the CI workflow where required.

### Automated model validation
Created `tests/test_model.py` to check:
1. Model artifact exists.
2. Model loads successfully.
3. The model expects the required 17 features.
4. Prediction returns a valid numeric value.
5. Valid categorical inputs are accepted.

### GitHub Actions — CI/CD
Workflow: `.github/workflows/ci-cd.yml`

```mermaid
flowchart TD
    A[Push or Pull Request] --> B[Checkout]
    B --> C[Set up Python 3.12]
    C --> D[Install dependencies]
    D --> E[Compile and validate application]
    E --> F[Run pytest model checks]
    F --> G{Checks pass?}
    G -->|No| H[Fail workflow]
    G -->|Yes| I[Set up Docker Buildx]
    I --> J[Authenticate to Docker Hub]
    J --> K[Build multi-platform image]
    K --> L[Publish image]
```

Recent GitHub Actions runs on `main` completed successfully, including the latest run after removal of the Hugging Face deployment automation. The model test suite previously passed all five checks, and Docker build/publish completed successfully.

## Technology stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| EDA / visualization | Matplotlib, Seaborn, Plotly |
| Machine learning | Scikit-learn, XGBoost |
| Preprocessing | StandardScaler, OneHotEncoder, ColumnTransformer |
| Model serialization | Joblib |
| Experiment tracking / registry | MLflow |
| Data versioning | DVC, Google Drive remote |
| Interfaces | Streamlit, Gradio |
| Containerization | Docker |
| Image registry | Docker Hub |
| Testing | pytest |
| CI/CD | GitHub Actions |

## Repository structure

```text
Mental-Tiredness-Score-Prediction/
├── app.py                          # Gradio app
├── streamlit_app.py                # Streamlit app
├── model.pkl                       # Exported pipeline for Gradio
├── models/
│   └── mental_tiredness_model.pkl  # Model artifact for Streamlit
├── data/                            # Dataset and processed data
├── notebooks/                       # EDA, training, and experiments
├── src/                              # Reusable scripts
├── monitoring/                       # Monitoring-related scripts
├── tests/
│   └── test_model.py                # Automated model tests
├── .github/workflows/
│   └── ci-cd.yml                    # CI/CD workflow
├── Dockerfile
├── requirements.txt
└── README.md
```

Some data and generated artifacts may be downloaded or created locally through DVC and project scripts rather than stored as ordinary source files.

## Run locally

### 1. Clone
```bash
git clone https://github.com/raviguna901/Mental-Tiredness-Score-Prediction.git
cd Mental-Tiredness-Score-Prediction
```

### 2. Create a virtual environment and activate it
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Retrieve DVC data if required
```bash
dvc pull
```
This requires access to the configured DVC remote.

### 5. Run tests
```bash
python -m pytest tests/test_model.py -v
```

### 6. Launch an app
```bash
# Streamlit
streamlit run streamlit_app.py

# Gradio
python app.py
```

## Project achievements

- Built a regression workflow using a 15,000-record dataset with mixed numerical and categorical inputs.
- Compared eight regression algorithms and explored hyperparameter optimization.
- Reported **MAE 4.66, RMSE 5.86, and R² 0.7697** on the evaluation set.
- Saved a reusable pipeline containing preprocessing and the trained estimator.
- Built separate Streamlit and Gradio prediction interfaces.
- Integrated MLflow experiment tracking and model registration.
- Used DVC and Google Drive remote storage for dataset versioning.
- Containerized the Streamlit application and published a Docker image.
- Automated model validation and Docker publishing with GitHub Actions.
- Verified successful CI/CD runs on the main branch.

## Current scope and limitations

MindMetric demonstrates an ML development and delivery workflow; it should not be described as a fully autonomous production MLOps platform yet.

- Streamlit prediction history is session-scoped, not persistent production telemetry.
- A small number of genuine prediction logs is not enough for statistically meaningful drift monitoring.
- Live performance monitoring, production drift detection, and automatic retraining should be considered future work unless separately configured and validated with sufficient real data.
- Hugging Face deployment automation was removed. The previous Space URL is not presented as a currently verified live demo.
- The model was evaluated on the available dataset; external validation and clinical interpretation are outside the project scope.

## Future improvements

- Collect representative real-world data with appropriate privacy and consent safeguards.
- Add durable prediction logging and monitoring storage.
- Establish validated data-drift and model-performance monitoring.
- Define retraining triggers and promotion criteria using fresh labeled data.
- Add model rollback and deployment health checks.
- Evaluate model performance across relevant data segments.

## Author

**Ravi Kiran Gandupalli**  
B.Tech — Computer Science and Engineering (Data Science)

- GitHub: [raviguna901](https://github.com/raviguna901)
- LinkedIn: [Ravi Kiran Gandupalli](https://www.linkedin.com/in/ravi-kiran-gandupalli-56482b291/)

<p align="center"><b>MindMetric — From Data to Deployment, with MLOps.</b></p>
