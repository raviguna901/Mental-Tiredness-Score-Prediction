# 🧠 MindMetric — Mental Tiredness Score Prediction

### An End-to-End Machine Learning & MLOps Project

**Predicting mental tiredness through behavioral, productivity, lifestyle, and environmental indicators.**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-blue?logo=mlflow)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-Data%20Versioning-945DD6)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?logo=githubactions)](https://github.com/features/actions)

**Live Application:** https://ravikira901-mindmetric.hf.space/

**GitHub Repository:** https://github.com/raviguna901/Mental-Tiredness-Score-Prediction

---

## 📌 1. Project Overview

Mental tiredness can be influenced by several factors, including workload, sleep quality, continuous screen exposure, frequent interruptions, decision-making, and environmental conditions.

MindMetric is an end-to-end machine learning project developed to predict a numerical mental tiredness score using these factors.

The project goes beyond training a machine learning model. It covers the complete machine learning lifecycle:

- Data understanding and preprocessing
- Exploratory Data Analysis
- Model development and comparison
- Hyperparameter optimization
- Model evaluation and selection
- Interactive application development
- Docker containerization
- Cloud deployment
- Experiment tracking and model management
- Dataset versioning
- Automated testing and CI/CD

**Objective:** Build a reproducible, deployable, and maintainable machine learning application.

> Note: MindMetric is an experimental predictive application, not a medical or psychological diagnostic system.

---

## 🏗️ 2. Project Architecture

```mermaid
flowchart TD
    A[Dataset - 15,000 Records] --> B[Data Understanding & EDA]
    B --> C[Preprocessing Pipeline]
    C --> D[Model Training & Comparison]
    D --> E[Hyperparameter Optimization]
    E --> F[Best Model - Ridge Regression]
    F --> G[Model Evaluation]
    G --> H[Streamlit Artifact - mental_tiredness_model.pkl]
    G --> H2[Gradio Artifact - model.pkl]

    D --> I[MLflow Experiment Tracking]
    F --> J[MLflow Model Registry]

    A --> K[DVC Data Versioning]

    H --> M[Streamlit Application]
    M --> P[Docker Image - Streamlit]
    P --> Q[Docker Hub]

    H2 --> N[Gradio Application]
    N --> O[Hugging Face Spaces]

    K --> R[GitHub Actions]
    H --> R
    R --> S[Automated Model Tests]
    S --> T[Docker Build & Push]
```

---

# 🚀 3. Project Development — Four Sprints

## Sprint 1 — Data Understanding & Preprocessing

**Goal:** Understand the dataset, identify relevant features, and prepare clean data for machine learning.

### Step 1. Dataset Collection

Worked with the Mental Tiredness Score Prediction dataset.

| Dataset property | Value |
|---|---:|
| Total records | 15,000 |
| Total columns | 18 |
| Input features | 17 |
| Target variable | 1 |
| Numerical features | 14 |
| Categorical features | 3 |

Target variable: `mental_tiredness_score`

### Step 2. Exploratory Data Analysis

Performed data exploration to understand:

- Dataset structure and data types
- Numerical feature distributions
- Categorical feature distributions
- Target variable distribution
- Relationships between input features and target
- Correlations between numerical variables

### Step 3. Data Preprocessing

Applied the following preprocessing operations:

- Identified numerical and categorical columns.
- Used `StandardScaler` for numerical features.
- Used `OneHotEncoder` for categorical features.
- Used `ColumnTransformer` to combine preprocessing operations.
- Used `handle_unknown='ignore'` for unseen categorical values.

### Step 4. Train-Test Split

Split the dataset into training and testing sets.

| Dataset | Records |
|---|---:|
| Training data | 12,000 |
| Testing data | 3,000 |
| Split ratio | 80:20 |

Used `random_state=42` for reproducibility.

### Sprint 1 Deliverables

- Dataset inspection and EDA
- Feature identification
- Numerical and categorical preprocessing
- Training and testing datasets
- Reusable preprocessing pipeline

---

## Sprint 2 — Model Building & Evaluation

**Goal:** Train different machine learning algorithms and identify a suitable baseline model.

### Step 1. Model Development

Implemented and evaluated multiple regression algorithms:

| Algorithm | Purpose |
|---|---|
| Linear Regression | Baseline regression |
| Ridge Regression | L2 regularization |
| Lasso Regression | L1 regularization |
| Decision Tree Regressor | Non-linear relationships |
| Random Forest Regressor | Ensemble learning |
| Gradient Boosting Regressor | Sequential boosting |
| Support Vector Regression | Kernel-based regression |
| XGBoost Regressor | Gradient-boosted trees |

### Step 2. Pipeline Development

Combined preprocessing and regression into a single Scikit-learn pipeline.

This ensures that the same transformations are applied consistently during training and prediction.

### Step 3. Model Evaluation

Evaluated the models using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

These metrics helped compare prediction errors and model performance.

### Sprint 2 Deliverables

- Multiple trained regression models
- Reusable ML pipelines
- Model comparison
- Evaluation using regression metrics

---

## Sprint 3 — Model Optimization & Final Model Selection

**Goal:** Improve model performance and select the final model based on evaluation results.

### Step 1. Regularization

Explored Ridge and Lasso regression to understand how regularization controls model complexity.

Ridge Regression uses L2 regularization:

\[
J(\beta)=MSE+\alpha\sum_{j=1}^{n}\beta_j^2
\]

The regularization parameter `alpha` controls the strength of the penalty.

### Step 2. Hyperparameter Optimization

Experimented with model parameters to improve generalization.

Optimization work included:

- Ridge alpha tuning
- Random Forest hyperparameter tuning
- XGBoost parameter tuning
- Comparison of optimized models

### Step 3. Final Model Selection

Selected **Ridge Regression with alpha = 10** based on held-out test performance.

### Step 4. Final Model Performance

| Evaluation metric | Score |
|---|---:|
| MAE | 4.66 |
| RMSE | 5.86 |
| R² Score | 0.7697 |
| Cross-validation RMSE | 5.97 |

### Understanding the results

- MAE of 4.66 means the average absolute prediction error is approximately 4.66 score units.
- RMSE of 5.86 indicates the model's error while penalizing larger errors more heavily.
- R² of approximately 0.77 indicates that the model explains around 77% of the target variance on the test set.

### Step 5. Model Serialization

Saved the complete fitted preprocessing and regression pipeline using Joblib.

Artifact:

`model.pkl`

The saved pipeline includes both preprocessing and the trained Ridge Regression estimator.

### Sprint 3 Deliverables

- Hyperparameter experiments
- Model comparison and final selection
- Final evaluation metrics
- Serialized machine learning pipeline

---

## Sprint 4 — Application Development & Deployment

**Goal:** Convert the trained model into an interactive application that users can access.

### Step 1. Streamlit Application

Developed an interactive Streamlit application (`streamlit_app.py`) to connect the machine learning model with a user-facing interface. This is the original college-project interface and is also the application packaged by the Dockerfile.

Application functionality included:

- Input collection for model features
- Mental tiredness score prediction
- Prediction history
- Visual representation of predictions
- Model performance information

The application loads the trained model and uses the complete preprocessing pipeline to generate predictions.

### Step 2. Application Integration

Integrated the model with the application layer.

The workflow:

1. User enters the input values.
2. Application collects the 17 features.
3. The saved pipeline preprocesses the input.
4. Ridge Regression generates the prediction.
5. The application displays the predicted score.

### Step 3. Gradio Application

Created a separate Gradio application (`app.py`) and deployed it to Hugging Face Spaces. It uses the exported `model.pkl` artifact, while the Streamlit application uses `models/mental_tiredness_model.pkl`.

### Step 4. Model Explainability

Added feature contribution explanations to the deployed Gradio application.

These contributions show how individual model inputs influence the predicted score.

They represent model behavior, not proof of causation.

### Sprint 4 Deliverables

- Interactive application
- Model integration
- Prediction interface
- Prediction history and visualization in the Streamlit version (session-scoped)
- Feature contribution explanations in the Gradio version

---

# 🐳 4. Docker — Application Containerization

**Objective:** Package the application and its dependencies into a portable container.

### Implementation

1. Created a Dockerfile.
2. Selected a Python base image.
3. Configured the application working directory.
4. Installed dependencies from `requirements.txt`.
5. Copied the application and required model artifacts.
6. Exposed the application port.
7. Configured the container startup command.

### Docker workflow

```text
Application Source Code
        |
        v
     Dockerfile
        |
        v
    Docker Build
        |
        v
   Docker Image
        |
        v
   Docker Container
        |
        v
   Running Application
```

### Docker Hub

Published the project image:

**Repository:** https://hub.docker.com/r/raviguna901/mindmetric-app

The GitHub Actions pipeline builds and publishes images for:

- `linux/amd64`
- `linux/arm64`

The current root `Dockerfile` builds the **Streamlit** application from `streamlit_app.py`, copies `models/` and `data/`, and exposes container port `8501`.

Example commands:

```bash
docker build -t raviguna901/mindmetric-app:v4 .

docker run -d --name mindmetric-streamlit -p 8501:8501 raviguna901/mindmetric-app:v4
```

If host port `8501` is already occupied, use another host port, for example `-p 8502:8501`, or let Docker choose one with `-P` and inspect it using `docker port mindmetric-streamlit 8501`.

The Gradio application is deployed separately on Hugging Face Spaces; it is not the entry point used by this Dockerfile.

---

# 🤗 5. Hugging Face Spaces — Cloud Deployment

**Objective:** Make the MindMetric application accessible through a public web interface.

Deployed the current Gradio application using Hugging Face Spaces.

**Live Demo:** https://ravikira901-mindmetric.hf.space/

### Deployment workflow

1. Created a Hugging Face Space.
2. Selected Gradio as the application SDK.
3. Prepared the application file.
4. Exported the trained model as `model.pkl`.
5. Added the required dependencies.
6. Uploaded the application and model.
7. Verified the hosted application.

### Current application capabilities

- Collects 17 input features.
- Generates mental tiredness predictions.
- Displays prediction results.
- Provides feature contribution explanations.
- Logs successful predictions to a CSV file.

The current Hugging Face deployment uses a bundled model artifact. It does not depend on the local MLflow tracking server.

---

# ⚙️ 6. MLOps — Managing the Machine Learning Lifecycle

**Objective:** Introduce reproducibility, experiment tracking, model management, data versioning, and automated validation.

## 6.1 MLflow — Experiment Tracking

Integrated MLflow to track machine learning experiments.

### What was implemented?

- Created the `MindMetric-Ridge-Experiments` experiment.
- Logged model parameters.
- Logged evaluation metrics.
- Compared experiment runs.
- Tracked Ridge Regression experiments.
- Tracked XGBoost experiments.
- Registered the selected Ridge model.

### MLflow Model Registry

Registered the model under:

`MindMetric-Ridge-Model`

Created the alias:

`champion`

This provides a consistent reference to the selected model version.

### MLflow workflow

```text
Model Training
      |
      v
MLflow Experiment
      |
      v
Parameter & Metric Logging
      |
      v
Experiment Comparison
      |
      v
Model Registration
      |
      v
Champion Alias
```

**Tracking UI:** `http://127.0.0.1:5001`

The MLflow tracking server used for this project is local. The Hugging Face application loads the exported model artifact separately.

## 6.2 DVC — Data Version Control

Used DVC to manage the dataset separately from the Git repository.

### Implementation

1. Initialized DVC in the project.
2. Added the dataset to DVC tracking.
3. Generated the `.dvc` metadata file.
4. Configured remote storage using Google Drive.
5. Integrated DVC data retrieval into GitHub Actions.

### Why DVC?

- Tracks dataset versions.
- Keeps large datasets outside normal Git tracking.
- Helps reproduce model experiments.
- Allows CI workflows to retrieve the required dataset.

## 6.3 Prediction History and Logging

The Streamlit application maintains prediction history in `st.session_state`. This history is available during the current session and is cleared when that session is reset; it is not persistent production logging.

The current Gradio source contains a CSV logging helper, but the prediction function must call that helper for records to be written. Therefore, CSV prediction logging should not be considered verified until that integration is enabled and tested.

Persistent storage must also be configured separately for logs collected inside a hosted application. The project does not currently claim persistent production logging or completed production drift monitoring.

---

# 🔄 7. GitHub Actions — CI/CD Automation

**Objective:** Automate application validation, model testing, and Docker image publishing.

Created a GitHub Actions workflow:

`.github/workflows/ci-cd.yml`

### Pipeline execution

```mermaid
flowchart TD
    A[Push to Main Branch] --> B[Checkout Repository]
    B --> C[Set Up Python 3.12]
    C --> D[Install DVC]
    D --> E[Pull Dataset]
    E --> F[Install Dependencies]
    F --> G[Validate Python Application]
    G --> H[Run Model Tests]
    H --> I{Tests Passed?}
    I -->|Yes| J[Set Up Docker Buildx]
    I -->|No| K[Stop Workflow]
    J --> L[Login to Docker Hub]
    L --> M[Build Docker Images]
    M --> N[Push Images to Docker Hub]
```

### Automated model testing

Created `tests/test_model.py`.

The tests validate:

1. Model artifact exists.
2. Model loads successfully.
3. Model has the expected 17 input features.
4. Prediction returns a valid numerical value.
5. Model accepts valid categorical inputs.

### Verified CI/CD results

**Latest successful workflow verified:** `Restore Streamlit app and configure Docker deployment` (MindMetric CI/CD workflow run #11, on `main`).

| Pipeline stage | Result |
|---|---|
| Python validation | Passed |
| Model loading | Passed |
| Feature validation | Passed |
| Prediction validation | Passed |
| Categorical input validation | Passed |
| Docker Buildx setup | Passed |
| Docker Hub authentication | Passed |
| Docker build and push | Passed |

**Automated tests: 5/5 passed.**

The pipeline successfully built and published multi-platform Docker images.

---

# 🧰 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Preprocessing | StandardScaler, OneHotEncoder, ColumnTransformer |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Application | Streamlit, Gradio |
| Deployment | Hugging Face Spaces |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Model Storage | Joblib |
| Remote Data Storage | Google Drive |
| Container Registry | Docker Hub |

---

# 📁 9. Important Project Artifacts

| File / Directory | Purpose |
|---|---|
| `data/` | Dataset and DVC-tracked data |
| `notebooks/` | Sprint-based experimentation |
| `app.py` | Gradio application entry point |
| `streamlit_app.py` | Streamlit college-project application and Docker entry point |
| `model.pkl` | Serialized fitted pipeline used by Gradio |
| `models/mental_tiredness_model.pkl` | Serialized model used by Streamlit |
| `tests/test_model.py` | Automated model tests |
| `monitoring/` | Prediction monitoring and drift scripts |
| `.github/workflows/ci-cd.yml` | GitHub Actions workflow |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container build instructions |
| `.dvc/` | DVC configuration and metadata |

---

# ▶️ 10. Run the Project Locally

Clone the repository:

```bash
git clone https://github.com/raviguna901/Mental-Tiredness-Score-Prediction.git

cd Mental-Tiredness-Score-Prediction
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If the dataset is required, retrieve it using DVC:

```bash
dvc pull
```

Run automated tests:

```bash
python -m pytest tests/test_model.py -v
```

Run either application separately:

```bash
# Streamlit college-project application
streamlit run streamlit_app.py

# Gradio application
python app.py
```

The root Dockerfile is configured for the Streamlit application. The Gradio application is deployed separately on Hugging Face Spaces.

---

# 📊 11. Key Project Achievements

- Developed an end-to-end regression pipeline using 15,000 records.
- Compared multiple machine learning algorithms.
- Selected Ridge Regression with alpha = 10.
- Achieved an R² score of approximately 0.77.
- Built separate Streamlit and Gradio prediction applications.
- Deployed the Gradio application on Hugging Face Spaces.
- Containerized the Streamlit application using Docker and published the image to Docker Hub.
- Implemented MLflow experiment tracking and model registration.
- Implemented DVC dataset versioning and retrieval.
- Automated model validation using pytest.
- Built a GitHub Actions CI/CD pipeline.
- Published multi-platform Docker images.

---

# 🔮 12. Future Improvements

- Collect more real production predictions.
- Configure persistent production logging.
- Implement data and prediction drift monitoring.
- Automate model retraining when justified by monitoring results.
- Add model performance monitoring over time.
- Improve deployment and model artifact management.

---

# 👨‍💻 13. Author

**Ravi Kiran Gandupalli**

B.Tech — Computer Science and Engineering (Data Science)

- GitHub: https://github.com/raviguna901
- LinkedIn: https://www.linkedin.com/in/ravi-kiran-gandupalli-56482b291/

---

### ⭐ If you find this project useful, consider giving the repository a star.

**MindMetric — From Data to Deployment, with MLOps.**
