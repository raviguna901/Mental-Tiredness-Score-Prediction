# 🧠 MindMetric --- Mental Tiredness Score Prediction

```{=html}
<p align="center">
```
`<strong>`{=html}An end-to-end machine learning project that estimates a
mental tiredness score from daily activity, sleep, workload, and
environmental factors.`</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<a href="https://mental-tiredness-score-prediction-by-ravi.streamlit.app/">`{=html}🚀
Live Demo`</a>`{=html}  • 
`<a href="https://github.com/raviguna901/Mental-Tiredness-Score-Prediction">`{=html}💻
GitHub Repository`</a>`{=html}
```{=html}
</p>
```

------------------------------------------------------------------------

## 📌 Project Overview

**MindMetric** predicts a numerical `mental_tiredness_score` from 17
input features covering daily decisions, context switching,
notifications, screen time, deep work, sleep, health habits, workload,
mood, work type, and work environment.

The project was developed in four sprints:

1.  **Sprint 1 --- Data Understanding & Preprocessing**
2.  **Sprint 2 --- Model Building & Comparison**
3.  **Sprint 3 --- Optimization & Final Model**
4.  **Sprint 4 --- Streamlit Deployment**

The selected model is a **Ridge Regression pipeline**. The deployed
Streamlit application allows users to enter feature values and receive a
prediction.

> **Disclaimer:** This is an experimental machine learning estimate, not
> a medical assessment or diagnosis. The score is not a clinical risk
> category.

## 🌐 Live Application

**[Open
MindMetric](https://mental-tiredness-score-prediction-by-ravi.streamlit.app/)**

## 🎯 Objectives

-   Explore and understand the dataset.
-   Build preprocessing for numerical and categorical features.
-   Train and compare regression algorithms.
-   Tune hyperparameters and evaluate feature engineering and ensemble
    approaches.
-   Select and save a final model pipeline.
-   Deploy an interactive prediction application.

## 📊 Dataset

  Property         Details
  ---------------- -------------------------------------------------
  Dataset file     `mental_tiredness_score_prediction_dataset.csv`
  Records          15,000
  Input features   17
  Target           `mental_tiredness_score`
  Training set     12,000 (80%)
  Test set         3,000 (20%)

### Feature groups

  -----------------------------------------------------------------------
  Group                               Features
  ----------------------------------- -----------------------------------
  Daily activity                      `number_of_decisions_made`,
                                      `context_switch_count`,
                                      `notifications_received`,
                                      `screen_time_min`, `deep_work_min`,
                                      `task_complexity_avg`,
                                      `caffeine_mg`

  Sleep and health                    `break_frequency`, `sleep_hours`,
                                      `deep_sleep_pct`, `hydration_l`

  Work and environment                `noise_level_db`, `temperature_c`,
                                      `workload_score`

  Categorical                         `mood`, `work_type`,
                                      `work_environment`
  -----------------------------------------------------------------------

## 🛠️ Sprint-by-Sprint Development

### Sprint 1 --- Data Understanding & Preprocessing

**Goal:** Understand the dataset and prepare it for machine learning.

**Work completed** - Loaded and inspected the dataset, its shape,
columns, data types, and descriptive statistics. - Checked missing
values and duplicate records. - Explored numerical and categorical
features through EDA. - Separated input features and the target
variable. - Split data into training and testing sets using an 80:20
split. - Built a preprocessing pipeline: - `StandardScaler` for
numerical features. - `OneHotEncoder` for categorical features.

**Deliverable:** Prepared training/testing data and a reusable
preprocessing pipeline.

### Sprint 2 --- Model Building & Comparison

**Goal:** Train regression models and compare their performance.

**Models evaluated** - Linear Regression - Ridge Regression - Lasso
Regression - Support Vector Regression (SVR) - Decision Tree Regressor -
Random Forest Regressor - Gradient Boosting Regressor

**Evaluation metrics:** MAE, RMSE, test R², and cross-validation R².

#### Model comparison

  -----------------------------------------------------------------------------
  Model                   Test MAE      Test RMSE        Test R²          CV R²
  ----------------- -------------- -------------- -------------- --------------
  Tuned Ridge              4.66050        5.85774       0.769747       0.759993
  (`alpha=10`)                                                   

  Tuned Lasso              4.66070        5.85785       0.769738       0.759993
  (`alpha=0.001`)                                                

  Linear Regression        4.66064        5.85775       0.769746       0.759991

  SVR                      5.03365        6.34377       0.729953       0.725353

  Gradient Boosting        5.27865        6.59565       0.708083       0.696962

  Random Forest            5.68141        7.08555       0.663108       0.650876

  Tuned Random             5.93180        7.39134       0.633402       0.625354
  Forest                                                         

  Decision Tree            7.73344        9.59872       0.381740       0.350436
  (`max_depth=5`)                                                

  Decision Tree            8.64531       10.85527       0.209275       0.190382
  (unrestricted)                                                 
  -----------------------------------------------------------------------------

**Outcome:** Tuned Ridge Regression achieved the best overall test
results, with Linear Regression and Lasso performing almost identically.

### Sprint 3 --- Optimization & Final Model

**Goal:** Optimize the model and select the final estimator.

**Work completed** - Tested additional engineered features; they did not
improve cross-validation performance, so the original 17 features were
retained. - Used permutation importance to assess feature
contributions. - Tested removing the three weakest features; performance
worsened, so all 17 features were kept. - Tuned model hyperparameters. -
Evaluated Voting and Stacking Regressors. - Selected Ridge Regression as
the final model.

#### Optimization comparison

  Approach                   Cross-validation RMSE
  ------------------------ -----------------------
  Tuned Ridge Regression                  5.968004
  Stacking Regressor                      5.969112
  Gradient Boosting                       6.289361
  Voting Regressor                        6.231093
  Random Forest                           7.173845

#### Final test-set performance

  Metric                  Result
  -------- ---------------------
  MAE                   **4.66**
  RMSE                  **5.86**
  R²         **0.7697 (76.97%)**

**Final artifact:** `models/mental_tiredness_model.pkl`

The saved pipeline accepts the original 17 input features and performs
preprocessing before prediction. The application loads this saved
pipeline; it does not retrain the model.

### Sprint 4 --- Streamlit Deployment

**Goal:** Build an interactive web interface and publish the model.

**Application features** - Dark-themed MindMetric interface. - Dashboard
with dataset and model information. - Input controls grouped into: -
Daily Activity - Sleep & Health - Work Environment - Prediction using
the saved Ridge Regression pipeline. - Estimated score and input
summary. - Session-based prediction history with a chart and table. -
About Model page with model details and evaluation metrics.

**Deployment platform:** Streamlit Community Cloud

**Live URL:**
https://mental-tiredness-score-prediction-by-ravi.streamlit.app/

**Outcome:** The application is deployed and has been confirmed running
successfully.

## 🧰 Technology Stack

  Area                Technology
  ------------------- -------------------------------
  Language            Python
  Data analysis       Pandas, NumPy
  Machine learning    Scikit-learn
  Preprocessing       StandardScaler, OneHotEncoder
  Model persistence   Joblib
  Web application     Streamlit
  Version control     Git, GitHub
  Hosting             Streamlit Community Cloud

## 📁 Repository Structure

``` text
Mental-Tiredness-Score-Prediction/
│
├── app.py
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   └── mental_tiredness_score_prediction_dataset.csv
│
├── models/
│   └── mental_tiredness_model.pkl
│
└── notebooks/
    └── Mental_Tiredness_Prediction(Sprint-1).ipynb
```

The notebook listed here is the Sprint 1 notebook. Add the Sprint 2 and
Sprint 3 notebooks or training scripts to GitHub if you want the full
development process to be reproducible from the repository.

## ⚙️ Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/raviguna901/Mental-Tiredness-Score-Prediction.git
cd Mental-Tiredness-Score-Prediction
```

### 2. Create and activate a virtual environment

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

``` bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

``` bash
streamlit run app.py
```

Open the local address printed in the terminal (usually
`http://localhost:8501`).

### Required files

The application expects the following files relative to the project
root:

``` text
models/mental_tiredness_model.pkl
data/mental_tiredness_score_prediction_dataset.csv
```

Both must be present for the app to load correctly.

## 🔄 Prediction Workflow

``` text
User enters 17 feature values
              |
              v
       Streamlit interface
              |
              v
        Input DataFrame
              |
              v
  Saved preprocessing pipeline
  (StandardScaler + OneHotEncoder)
              |
              v
       Ridge Regression
              |
              v
    Predicted tiredness score
              |
              v
  Result, input summary and history
```

## 🔭 Future MLOps Roadmap

The following are **planned improvements**, not completed features:

  -----------------------------------------------------------------------
  Planned component       Purpose                 Status
  ----------------------- ----------------------- -----------------------
  MLflow                  Track experiments,      Planned
                          parameters, metrics,    
                          and artifacts           

  DVC                     Version datasets and    Planned
                          make training pipelines 
                          reproducible            

  Docker                  Package the application Planned
                          and dependencies        

  GitHub Actions          Automate tests and      Planned
                          CI/CD workflows         

  Model monitoring        Monitor data and        Planned
                          prediction drift        
  -----------------------------------------------------------------------

## 👨‍💻 Author

**Ravi Kiran Gandupalli**

-   GitHub: [raviguna901](https://github.com/raviguna901)
-   LinkedIn: [Ravi Kiran
    Gandupalli](https://www.linkedin.com/in/ravi-kiran-gandupalli-56482b291/)

------------------------------------------------------------------------

```{=html}
<p align="center">
```
Built as an end-to-end machine learning project --- from data
understanding to deployment.
```{=html}
</p>
```
