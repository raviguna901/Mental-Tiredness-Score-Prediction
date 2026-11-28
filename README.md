
# 🧠 MindMetric — Mental Tiredness Score Prediction

**An end-to-end machine learning project that predicts mental tiredness scores using daily activity, sleep, workload, and environmental factors.**

[🚀 Live Demo](https://mental-tiredness-score-prediction-by-ravi.streamlit.app/) | [💻 GitHub Repository](https://github.com/raviguna901/Mental-Tiredness-Score-Prediction)

---

## 📌 Project Overview

MindMetric is a machine learning regression project designed to estimate a person's mental tiredness score based on daily activities, sleep patterns, health habits, workload, and working environment.

The project follows an end-to-end machine learning workflow, including:

- Data collection and understanding
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Feature engineering
- Model training and comparison
- Hyperparameter tuning
- Model evaluation
- Streamlit application development
- Model deployment

## 🎯 Project Objectives

- Predict mental tiredness scores using machine learning.
- Identify factors associated with mental tiredness.
- Compare multiple regression algorithms.
- Optimize model performance.
- Deploy the final model through an interactive web application.

## 📊 Dataset Information

| Property | Description |
|---|---|
| Dataset | Mental Tiredness Score Prediction |
| Total Records | 15,000 |
| Total Columns | 18 |
| Input Features | 17 |
| Target Variable | mental_tiredness_score |
| Problem Type | Regression |

### Features

**Daily Activity**
- `number_of_decisions_made`
- `context_switch_count`
- `notifications_received`
- `screen_time_min`
- `deep_work_min`

**Workload**
- `task_complexity_avg`
- `workload_score`
- `work_type`

**Sleep and Health**
- `sleep_hours`
- `deep_sleep_pct`
- `caffeine_mg`
- `break_frequency`
- `hydration_l`

**Environment**
- `noise_level_db`
- `temperature_c`
- `work_environment`

**Other**
- `mood`

**Target Variable:** `mental_tiredness_score`

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development | Jupyter Notebook |
| Version Control | Git, GitHub |

---

# 🚀 Project Development

## Sprint 1 — Data Understanding and Preprocessing

Completed tasks:

- Dataset loading and inspection
- Exploratory Data Analysis
- Missing value analysis
- Duplicate checking
- Feature identification
- Train-test splitting
- Numerical feature scaling
- Categorical feature encoding
- Preprocessing pipeline creation

## Sprint 2 — Model Building and Comparison

Multiple regression algorithms were trained and evaluated.

### Model Performance

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Tuned Ridge Regression | 4.6605 | 5.8577 | 0.7697 |
| Tuned Lasso Regression | 4.6607 | 5.8579 | 0.7697 |
| Linear Regression | 4.6606 | 5.8578 | 0.7697 |
| SVR | 5.0337 | 6.3438 | 0.7300 |
| Gradient Boosting | 5.2787 | 6.5957 | 0.7081 |
| Random Forest | 5.6814 | 7.0856 | 0.6631 |
| Tuned Random Forest | 5.9318 | 7.3913 | 0.6334 |
| Decision Tree (Depth 5) | 7.7334 | 9.5987 | 0.3817 |
| Decision Tree | 8.6453 | 10.8553 | 0.2093 |

Ridge Regression achieved the best overall test performance.

## Sprint 3 — Optimization and Final Model

Optimization techniques included:

- Feature engineering experiments
- Permutation feature importance
- Feature selection experiments
- Hyperparameter tuning
- Ensemble learning experiments
- Final model selection

### Hyperparameter Tuning Results

| Model | Best CV RMSE |
|---|---:|
| Ridge Regression | 5.9680 |
| Gradient Boosting | 6.2894 |
| Random Forest | 7.1738 |

### Ensemble Learning Results

| Model | RMSE |
|---|---:|
| Voting Regressor | 6.2311 |
| Stacking Regressor | 5.9691 |

After comparing the results, Ridge Regression was selected as the final model.

### Final Model Performance

| Metric | Score |
|---|---:|
| MAE | 4.66 |
| RMSE | 5.86 |
| R² Score | 0.7697 |

**Final R² Score: 76.97%**

The final model is saved as:

`models/mental_tiredness_model.pkl`

The saved pipeline includes preprocessing and prediction, so the application can accept the original input features directly.

## Sprint 4 — Streamlit Application and Deployment

Developed an interactive Streamlit application.

### Application Features

- Interactive input controls
- Mental tiredness score prediction
- Prediction result display
- Input summary
- Prediction history
- Prediction history visualization
- Model information and evaluation metrics

### Live Application

🚀 [Open MindMetric Live Demo](https://mental-tiredness-score-prediction-by-ravi.streamlit.app/)

---

## 📁 Project Structure

```text
Mental-Tiredness-Score-Prediction/
│
├── data/
│   └── mental_tiredness_score_prediction_dataset.csv
│
├── models/
│   └── mental_tiredness_model.pkl
│
├── notebooks/
│   └── Mental_Tiredness_Prediction(Sprint-1).ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/raviguna901/Mental-Tiredness-Score-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Mental-Tiredness-Score-Prediction
```

### 3. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 4. Activate the Environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

---

## 🔄 Machine Learning Workflow

```text
Dataset
   |
   v
Data Understanding
   |
   v
Exploratory Data Analysis
   |
   v
Data Preprocessing
   |
   v
Train-Test Split
   |
   v
Model Training
   |
   v
Model Comparison
   |
   v
Hyperparameter Tuning
   |
   v
Final Model Selection
   |
   v
Model Serialization
   |
   v
Streamlit Application
   |
   v
Deployment
```

## 📈 Future Improvements

The following MLOps improvements are planned:

- [ ] MLflow — Experiment Tracking
- [ ] DVC — Data and Model Versioning
- [ ] Docker — Application Containerization
- [ ] GitHub Actions — CI/CD Automation
- [ ] Evidently AI — Model Monitoring and Data Drift Detection
- [ ] Model Retraining Pipeline

*These are planned improvements, not yet completed project components.*

---

## 👨‍💻 Author

**Ravi Kiran Gandupalli**

B.Tech — Computer Science and Engineering (Data Science)

- GitHub: [raviguna901](https://github.com/raviguna901)
- LinkedIn: [Ravi Kiran Gandupalli](https://www.linkedin.com/in/ravi-kiran-gandupalli-56482b291/)

---

## ⭐ Support

If you find this project useful, consider giving the repository a star!

**Built with Python, Machine Learning, and Streamlit.**
