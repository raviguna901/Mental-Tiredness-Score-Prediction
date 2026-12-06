from pathlib import Path
import json
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mental_tiredness_model.pkl"
DATA_PATH = BASE_DIR / "data" / "mental_tiredness_score_prediction_dataset.csv"
LOG_PATH = BASE_DIR / "monitoring" / "prediction_logs.csv"
REPORT_DIR = BASE_DIR / "reports"

DRIFT_SUMMARY_PATH = REPORT_DIR / "drift_summary.json"
DRIFT_CSV_PATH = REPORT_DIR / "feature_drift.csv"
PERFORMANCE_PATH = REPORT_DIR / "performance_report.json"
PERFORMANCE_ALERT_PATH = REPORT_DIR / "performance_alerts.json"
DRIFT_ALERT_PATH = REPORT_DIR / "drift_alerts.json"

TARGET = "mental_tiredness_score"

NUMERIC_FEATURES = [
    "number_of_decisions_made",
    "context_switch_count",
    "notifications_received",
    "screen_time_min",
    "deep_work_min",
    "task_complexity_avg",
    "caffeine_mg",
    "break_frequency",
    "sleep_hours",
    "deep_sleep_pct",
    "hydration_l",
    "noise_level_db",
    "temperature_c",
    "workload_score",
]

CATEGORICAL_FEATURES = ["mood", "work_type", "work_environment"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LOG_COLUMNS = [
    "number_of_decisions_made",
    "context_switch_count",
    "notifications_received",
    "screen_time_min",
    "deep_work_min",
    "task_complexity_avg",
    "caffeine_mg",
    "sleep_hours",
    "deep_sleep_pct",
    "hydration_l",
    "break_frequency",
    "noise_level_db",
    "temperature_c",
    "workload_score",
    "mood",
    "work_type",
    "work_environment",
    "predicted_mental_tiredness_score",
    "timestamp",
]

st.set_page_config(
    page_title="MindMetric | ML Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# VISUAL DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080d18;
        --panel: #111c2e;
        --panel-2: #16243a;
        --border: rgba(148, 170, 205, .16);
        --muted: #91a4bf;
        --text: #edf4ff;
        --blue: #56b4ff;
        --cyan: #62e0d2;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(28, 100, 170, .22), transparent 32%),
            radial-gradient(circle at 95% 10%, rgba(42, 180, 170, .10), transparent 26%),
            linear-gradient(145deg, #080d18 0%, #0b1424 55%, #0a1220 100%);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: rgba(8, 16, 29, .97);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * { color: #dce8fa; }

    .main .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0 18px 0;
    }

    .brand-mark {
        width: 44px;
        height: 44px;
        display: grid;
        place-items: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #167bd6, #36c6c2);
        box-shadow: 0 8px 28px rgba(30, 145, 210, .25);
        font-size: 23px;
    }

    .brand-name { font-size: 20px; font-weight: 800; letter-spacing: -.5px; }
    .brand-sub { color: #8ea5c3; font-size: 11px; letter-spacing: 1.5px; text-transform: uppercase; }

    .eyebrow {
        color: #69c7ff;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero {
        padding: 30px 32px;
        border: 1px solid var(--border);
        border-radius: 22px;
        background:
            radial-gradient(circle at 85% 20%, rgba(49, 165, 218, .19), transparent 30%),
            linear-gradient(120deg, rgba(21, 42, 69, .96), rgba(15, 29, 49, .92));
        margin-bottom: 24px;
        box-shadow: 0 18px 55px rgba(0,0,0,.16);
    }

    .hero h1 {
        color: #f4f8ff;
        font-size: clamp(30px, 4vw, 44px);
        line-height: 1.12;
        letter-spacing: -1.5px;
        margin: 0 0 10px 0;
        font-weight: 800;
    }

    .hero p { color: #a9bdd7; font-size: 15px; margin: 0; max-width: 760px; }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(23, 41, 65, .96), rgba(16, 30, 49, .96));
        border: 1px solid var(--border);
        padding: 18px 20px;
        border-radius: 17px;
        min-height: 112px;
    }

    div[data-testid="stMetricLabel"] { color: #9fb4d0; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #78caff; font-weight: 800; }
    div[data-testid="stMetricDelta"] { font-size: 12px; }

    .section-kicker {
        color: #70c7f8;
        font-size: 11px;
        letter-spacing: 1.7px;
        text-transform: uppercase;
        font-weight: 800;
        margin: 4px 0 8px 0;
    }

    .info-card {
        border: 1px solid var(--border);
        border-radius: 17px;
        background: rgba(18, 32, 52, .88);
        padding: 18px 20px;
        min-height: 118px;
    }

    .info-card .card-label {
        color: #94aac7;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }

    .info-card .card-value {
        color: #f1f7ff;
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
    }

    .info-card .card-note { color: #91a5bf; font-size: 12px; margin-top: 4px; }

    .stButton > button, .stFormSubmitButton > button {
        border: 0;
        border-radius: 11px;
        color: white;
        font-weight: 700;
        background: linear-gradient(90deg, #1479d2, #20a6c9);
        padding: .65rem 1.1rem;
        box-shadow: 0 7px 22px rgba(25, 137, 205, .18);
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        border: 0;
        color: white;
        filter: brightness(1.12);
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(20, 37, 59, .8);
        border-radius: 10px 10px 0 0;
        padding: 10px 16px;
    }

    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    hr { border-color: var(--border); }

    .footer {
        color: #7187a4;
        text-align: center;
        font-size: 12px;
        padding: 18px 0 4px 0;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD RESOURCES
# =========================================================

@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


def read_json(path):
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
    df = load_dataset(str(DATA_PATH))
except Exception as error:
    st.error("Could not load the model or dataset.")
    st.exception(error)
    st.stop()

missing_columns = [c for c in ALL_FEATURES + [TARGET] if c not in df.columns]
if missing_columns:
    st.error(f"Dataset is missing required columns: {missing_columns}")
    st.stop()

for column in NUMERIC_FEATURES + [TARGET]:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# =========================================================
# SESSION STATE AND HELPERS
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "last_input" not in st.session_state:
    st.session_state.last_input = None


def add_numeric_input(feature):
    series = df[feature].dropna()
    label = feature.replace("_", " ").title()

    if series.empty:
        st.warning(f"No valid dataset values for {label}.")
        return 0.0

    minimum = float(series.min())
    maximum = float(series.max())
    default = float(series.median())

    if minimum == maximum:
        return st.number_input(
            label, value=default, key=f"input_{feature}"
        )

    integer_values = (
        (series % 1 == 0).all()
        and minimum.is_integer()
        and maximum.is_integer()
    )
    step = 1.0 if integer_values else max((maximum - minimum) / 100, 0.01)

    return st.slider(
        label,
        min_value=minimum,
        max_value=maximum,
        value=min(max(default, minimum), maximum),
        step=step,
        key=f"input_{feature}",
    )


def add_categorical_input(feature):
    categories = sorted(df[feature].dropna().astype(str).unique().tolist())
    if not categories:
        st.warning(f"No categories available for {feature}.")
        return None
    return st.selectbox(
        feature.replace("_", " ").title(),
        options=categories,
        key=f"input_{feature}",
    )


def log_prediction(input_df, prediction):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    log_entry = input_df.copy()
    log_entry["predicted_mental_tiredness_score"] = float(prediction)
    log_entry["timestamp"] = datetime.now().astimezone().isoformat()
    log_entry = log_entry[LOG_COLUMNS]

    if LOG_PATH.exists() and LOG_PATH.stat().st_size > 0:
        existing_columns = pd.read_csv(LOG_PATH, nrows=0).columns.tolist()
        if existing_columns != LOG_COLUMNS:
            raise ValueError(
                "Prediction log has an unexpected column structure. "
                "Back up and correct its header before appending."
            )

    log_entry.to_csv(
        LOG_PATH,
        mode="a",
        header=not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0,
        index=False,
    )


def page_hero(kicker, title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{kicker}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_metric(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">🧠</div>
            <div>
                <div class="brand-name">MindMetric</div>
                <div class="brand-sub">Machine Learning Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "Prediction History",
            "Model Monitoring",
            "About Model",
        ],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**MODEL SNAPSHOT**")
    st.write("Algorithm · Ridge Regression")
    st.write(f"Features · {len(ALL_FEATURES)}")
    st.write(f"Dataset · {len(df):,} records")
    st.caption("MindMetric · ML Operations Workspace")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":
    page_hero(
        "INTELLIGENCE / PREDICTION",
        "Understand your mental load.",
        "Explore how daily activity, sleep, workload and environment relate "
        "to an estimated mental tiredness score.",
    )

    log_count = 0
    if LOG_PATH.exists():
        try:
            log_count = len(pd.read_csv(LOG_PATH))
        except Exception:
            log_count = 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Input features", len(ALL_FEATURES))
    c3.metric("Model", "Ridge")
    c4.metric("Logged predictions", f"{log_count:,}")

    st.markdown('<div class="section-kicker">Prediction workspace</div>', unsafe_allow_html=True)
    st.subheader("Build a prediction from your daily information")
    st.caption("Values are bounded by the ranges present in the training dataset.")

    with st.form("prediction_form"):
        tab_activity, tab_health, tab_environment = st.tabs(
            ["📊 Daily activity", "😴 Sleep & health", "🌍 Work environment"]
        )

        numeric_inputs = {}
        categorical_inputs = {}

        with tab_activity:
            st.markdown("**Activity and cognitive workload**")
            col_a, col_b = st.columns(2)
            activity_features = [
                "number_of_decisions_made",
                "context_switch_count",
                "notifications_received",
                "screen_time_min",
                "deep_work_min",
                "task_complexity_avg",
                "caffeine_mg",
            ]
            for index, feature in enumerate(activity_features):
                with (col_a if index % 2 == 0 else col_b):
                    numeric_inputs[feature] = add_numeric_input(feature)

        with tab_health:
            st.markdown("**Recovery and daily habits**")
            col_a, col_b = st.columns(2)
            health_features = [
                "sleep_hours",
                "deep_sleep_pct",
                "hydration_l",
                "break_frequency",
            ]
            for index, feature in enumerate(health_features):
                with (col_a if index % 2 == 0 else col_b):
                    numeric_inputs[feature] = add_numeric_input(feature)

        with tab_environment:
            st.markdown("**Environmental and work context**")
            col_a, col_b = st.columns(2)
            environment_features = [
                "noise_level_db",
                "temperature_c",
                "workload_score",
            ]
            for index, feature in enumerate(environment_features):
                with (col_a if index % 2 == 0 else col_b):
                    numeric_inputs[feature] = add_numeric_input(feature)

            st.markdown("**Personal and work details**")
            cat_cols = st.columns(3)
            for column, feature in zip(cat_cols, CATEGORICAL_FEATURES):
                with column:
                    categorical_inputs[feature] = add_categorical_input(feature)

        st.divider()
        submitted = st.form_submit_button(
            "✨ Generate prediction",
            use_container_width=True,
        )

    if submitted:
        input_values = {**numeric_inputs, **categorical_inputs}
        input_df = pd.DataFrame(
            [[input_values[feature] for feature in ALL_FEATURES]],
            columns=ALL_FEATURES,
        )

        try:
            prediction = float(model.predict(input_df)[0])
            log_prediction(input_df, prediction)

            st.session_state.last_prediction = prediction
            st.session_state.last_input = input_df.copy()
            st.session_state.history.append(
                {
                    "Prediction": prediction,
                    "Time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

            st.success("Prediction generated and logged successfully.")
            st.markdown('<div class="section-kicker">Your result</div>', unsafe_allow_html=True)
            result_col, note_col = st.columns([1, 2])
            with result_col:
                st.metric("Estimated mental tiredness score", f"{prediction:.2f}")
            with note_col:
                st.info(
                    "This is a machine-learning estimate, not a medical diagnosis "
                    "or a clinically validated risk category."
                )

            with st.expander("View input summary"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)

        except Exception as error:
            st.error("Prediction could not be generated.")
            st.exception(error)

    if st.session_state.last_prediction is not None:
        st.divider()
        st.caption(
            f"Last session prediction: {st.session_state.last_prediction:.2f}"
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":
    page_hero(
        "ACTIVITY / HISTORY",
        "Prediction history.",
        "Review predictions generated during this browser session and inspect "
        "the latest records saved to the local production log.",
    )

    history_df = pd.DataFrame(st.session_state.history)
    total_session = len(history_df)

    col1, col2 = st.columns(2)
    col1.metric("Session predictions", total_session)

    if LOG_PATH.exists():
        try:
            all_logs = pd.read_csv(LOG_PATH)
            col2.metric("Total logged predictions", len(all_logs))
        except Exception:
            all_logs = pd.DataFrame()
            col2.metric("Total logged predictions", "Unavailable")
    else:
        all_logs = pd.DataFrame()
        col2.metric("Total logged predictions", 0)

    st.subheader("This session")
    if not history_df.empty:
        st.line_chart(history_df.set_index("Time")["Prediction"])
        st.dataframe(history_df.iloc[::-1], use_container_width=True, hide_index=True)
        if st.button("Clear session history"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.session_state.last_input = None
            st.rerun()
    else:
        st.info("No predictions have been generated in this session yet.")

    st.divider()
    st.subheader("Persisted prediction log")
    if not all_logs.empty:
        st.dataframe(all_logs.tail(20).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.info("No persisted prediction records are available.")


# =========================================================
# MODEL MONITORING
# =========================================================

elif page == "Model Monitoring":
    page_hero(
        "ML OPERATIONS / OBSERVABILITY",
        "Model monitoring center.",
        "A consolidated view of prediction activity, feature drift, benchmark "
        "performance and generated alerts.",
    )

    drift_summary = read_json(DRIFT_SUMMARY_PATH)
    drift_alerts_data = read_json(DRIFT_ALERT_PATH)
    performance = read_json(PERFORMANCE_PATH)
    performance_alerts_data = read_json(PERFORMANCE_ALERT_PATH)

    if LOG_PATH.exists():
        try:
            production_logs = pd.read_csv(LOG_PATH)
        except Exception:
            production_logs = pd.DataFrame()
    else:
        production_logs = pd.DataFrame()

    production_count = len(production_logs)
    drift_alerts = drift_alerts_data.get("alerts", [])
    performance_alerts = performance_alerts_data.get("alerts", [])

    drift_status = drift_summary.get(
        "status",
        drift_summary.get("overall_status", "Report unavailable"),
    )
    performance_status = performance.get("status", "Report unavailable")

    st.markdown('<div class="section-kicker">System overview</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Production predictions", f"{production_count:,}")
    k2.metric("Data drift status", str(drift_status))
    k3.metric("Drift alerts", len(drift_alerts))
    k4.metric("Performance status", str(performance_status))

    st.caption(
        "Reports are read from the existing files in the reports/ directory. "
        "Use the monitoring scripts to regenerate them."
    )
    st.divider()

    # Data drift
    st.markdown('<div class="section-kicker">01 / Data quality</div>', unsafe_allow_html=True)
    st.subheader("Feature drift analysis")

    if drift_summary:
        d1, d2, d3 = st.columns(3)
        d1.metric(
            "Reference records",
            drift_summary.get("reference_records", "N/A"),
        )
        d2.metric(
            "Current records",
            drift_summary.get("current_records", "N/A"),
        )
        drifted_count = drift_summary.get(
            "drift_detected",
            drift_summary.get("drifted_features", len(drift_alerts)),
        )
        d3.metric("Drifted features", drifted_count)
    else:
        st.warning("Drift summary not found. Run the drift monitoring script.")

    if DRIFT_CSV_PATH.exists():
        try:
            drift_df = pd.read_csv(DRIFT_CSV_PATH)
            st.markdown("**Feature-level results**")
            st.dataframe(drift_df, use_container_width=True, hide_index=True)

            if {"feature", "effect_size"}.issubset(drift_df.columns):
                effect_df = drift_df[["feature", "effect_size"]].copy()
                effect_df["effect_size"] = pd.to_numeric(
                    effect_df["effect_size"], errors="coerce"
                )
                effect_df = effect_df.dropna().set_index("feature")
                if not effect_df.empty:
                    st.markdown("**Effect size by feature**")
                    st.bar_chart(effect_df)
        except Exception as error:
            st.error(f"Could not read feature drift report: {error}")
    else:
        st.info("Feature drift report is not available yet.")

    if drift_alerts:
        st.warning(f"{len(drift_alerts)} feature drift alert(s) are recorded.")
        st.dataframe(pd.DataFrame(drift_alerts), use_container_width=True, hide_index=True)
    else:
        st.success("No feature drift alerts are recorded in the current alert report.")

    st.info(
        "Interpretation note: the current drift experiment was generated using "
        "synthetic test records. It demonstrates the monitoring pipeline; it is "
        "not evidence of drift in genuine production traffic."
    )

    st.divider()

    # Performance monitoring
    st.markdown('<div class="section-kicker">02 / Model quality</div>', unsafe_allow_html=True)
    st.subheader("Benchmark performance")

    current_metrics = performance.get("current_metrics", {})
    baseline_metrics = performance.get("baseline_metrics", {})
    comparison = performance.get("comparison", {})

    if current_metrics:
        p1, p2, p3 = st.columns(3)
        p1.metric("MAE", safe_metric(current_metrics.get("MAE")))
        p2.metric("RMSE", safe_metric(current_metrics.get("RMSE")))
        p3.metric("R² score", safe_metric(current_metrics.get("R2")))

        st.markdown("**Baseline versus current benchmark**")
        if comparison:
            comparison_df = pd.DataFrame(comparison).T
            st.dataframe(comparison_df, use_container_width=True)
        else:
            comparison_rows = []
            for metric, current_value in current_metrics.items():
                comparison_rows.append(
                    {
                        "Metric": metric,
                        "Baseline": baseline_metrics.get(metric, "N/A"),
                        "Current": current_value,
                    }
                )
            st.dataframe(
                pd.DataFrame(comparison_rows),
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Evaluation type: {performance.get('evaluation_type', 'Not specified')} · "
            f"Test records: {performance.get('test_records', 'N/A')}"
        )
    else:
        st.warning("Performance report not found. Run the performance monitoring script.")

    if performance_alerts:
        st.error(f"{len(performance_alerts)} model performance alert(s) recorded.")
        st.dataframe(
            pd.DataFrame(performance_alerts),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No performance degradation alerts are recorded.")

    st.warning(
        "The current performance report is a held-out benchmark using labeled "
        "dataset records. It is not live production performance monitoring. "
        "Production MAE/RMSE/R² require actual ground-truth labels for logged predictions."
    )

    st.divider()

    # Live prediction analytics (based on persisted prediction logs)
    st.markdown('<div class="section-kicker">03 / Production activity</div>', unsafe_allow_html=True)
    st.subheader("Live prediction analytics")

    prediction_column = "predicted_mental_tiredness_score"
    if not production_logs.empty and prediction_column in production_logs.columns:
        analytics_logs = production_logs.copy()
        analytics_logs[prediction_column] = pd.to_numeric(
            analytics_logs[prediction_column], errors="coerce"
        )
        analytics_logs = analytics_logs.dropna(subset=[prediction_column])

        if "timestamp" in analytics_logs.columns:
            analytics_logs["timestamp"] = (
        analytics_logs["timestamp"].astype(str)
    )
        analytics_logs = analytics_logs.sort_values("timestamp")

        scores = analytics_logs[prediction_column]

        if not scores.empty:
            # Prediction KPIs
            st.markdown("**Prediction overview**")
            a, b, c, d = st.columns(4)
            a.metric("Total predictions", f"{len(scores):,}")
            b.metric("Average score", f"{scores.mean():.2f}")
            c.metric("Lowest score", f"{scores.min():.2f}")
            d.metric("Highest score", f"{scores.max():.2f}")

            st.caption(
                f"Prediction standard deviation: {scores.std():.2f}" if len(scores) > 1
                else "Only one prediction is available; standard deviation needs at least two records."
            )

            # Prediction trend
            if "timestamp" in analytics_logs.columns:
                valid_time_logs = analytics_logs.dropna(subset=["timestamp"]).copy()
                if not valid_time_logs.empty:
                    daily_counts = (
                        valid_time_logs.assign(
                            date=valid_time_logs["timestamp"].astype(str).str[:10]
                        )
                        .groupby("date")
                        .size()
                        .rename("Predictions")
                    )
                    st.markdown("**Prediction volume by day**")
                    st.bar_chart(daily_counts)

                    trend = valid_time_logs.set_index("timestamp")[[prediction_column]]
                    st.markdown("**Predicted tiredness score over time**")
                    st.line_chart(trend)

            # Feature trends
            available_numeric = [
                feature for feature in NUMERIC_FEATURES
                if feature in analytics_logs.columns
            ]
            if available_numeric:
                st.markdown("**Input feature trends**")
                default_features = [
                    feature for feature in [
                        "sleep_hours", "workload_score", "deep_work_min",
                        "context_switch_count"
                    ] if feature in available_numeric
                ]
                selected_features = st.multiselect(
                    "Choose input features to inspect",
                    options=available_numeric,
                    default=default_features,
                    key="monitoring_feature_selection",
                )
                if selected_features:
                    feature_data = analytics_logs[selected_features].copy()
                    for feature in selected_features:
                        feature_data[feature] = pd.to_numeric(
                            feature_data[feature], errors="coerce"
                        )
                    feature_data = feature_data.dropna(how="all")
                    st.line_chart(feature_data.reset_index(drop=True))
                else:
                    st.info("Select at least one feature to display its trend.")

            # Configurable score alert threshold based on the training target distribution
            st.markdown("**High prediction alerts**")
            if TARGET in df.columns:
                target_values = pd.to_numeric(df[TARGET], errors="coerce").dropna()
                suggested_threshold = (
                    float(target_values.quantile(0.90)) if not target_values.empty else 70.0
                )
            else:
                suggested_threshold = 70.0

            threshold_min = float(min(scores.min(), suggested_threshold))
            threshold_max = float(max(scores.max(), suggested_threshold))
            if threshold_min == threshold_max:
                threshold_max = threshold_min + 1.0

            threshold = st.slider(
                "Flag predictions at or above this score",
                min_value=threshold_min,
                max_value=threshold_max,
                value=min(max(suggested_threshold, threshold_min), threshold_max),
                step=max((threshold_max - threshold_min) / 100, 0.01),
                key="prediction_alert_threshold",
            )
            high_predictions = analytics_logs[
                analytics_logs[prediction_column] >= threshold
            ].copy()
            alert_col1, alert_col2 = st.columns(2)
            alert_col1.metric("Flagged predictions", f"{len(high_predictions):,}")
            alert_col2.metric(
                "Share of predictions flagged",
                f"{(len(high_predictions) / len(analytics_logs) * 100):.1f}%",
            )
            if not high_predictions.empty:
                st.warning(
                    f"{len(high_predictions)} prediction(s) meet or exceed the selected threshold."
                )
                st.dataframe(
                    high_predictions.tail(10).iloc[::-1],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No logged predictions meet the selected threshold.")

            st.caption(
                "Alert threshold defaults to the 90th percentile of the training target. "
                "This is a project monitoring flag, not a medical or clinical risk threshold."
            )

            st.markdown("**Latest production records**")
            st.dataframe(
                analytics_logs.tail(10).iloc[::-1],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Prediction records exist, but no valid numeric prediction scores were found.")
    else:
        st.info(
            "No production predictions have been logged yet. Generate predictions "
            "from the Dashboard to populate this section."
        )

    st.divider()
    if st.button("↻ Refresh monitoring reports"):
        st.cache_data.clear()
        st.rerun()


# =========================================================
# ABOUT MODEL
# =========================================================

elif page == "About Model":
    page_hero(
        "PROJECT / MODEL CARD",
        "Inside the MindMetric model.",
        "A concise overview of the model pipeline, evaluation and dataset used "
        "by this application.",
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "Ridge Regression")
    c2.metric("Input features", len(ALL_FEATURES))
    c3.metric("Dataset records", f"{len(df):,}")

    st.subheader("How a prediction is generated")
    st.markdown(
        """
        1. A user enters activity, sleep, health and environment information.
        2. The saved scikit-learn pipeline applies its fitted preprocessing.
        3. Ridge Regression generates the estimated mental tiredness score.
        4. The application appends the input and prediction to the local CSV log.
        """
    )

    st.subheader("Model evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test MAE", "4.66")
    m2.metric("Test RMSE", "5.86")
    m3.metric("Test R²", "0.7697")

    st.caption(
        "These are the previously recorded held-out evaluation metrics. "
        "They describe benchmark performance, not live production performance."
    )

    st.subheader("Input features")
    st.write("**Numerical features**")
    st.write(", ".join(NUMERIC_FEATURES))
    st.write("**Categorical features**")
    st.write(", ".join(CATEGORICAL_FEATURES))

    st.subheader("Dataset preview")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    st.info(
        "The model output is an estimate for informational and project purposes. "
        "It is not a medical diagnosis or a clinically validated assessment."
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()
st.markdown(
    """
    <div class="footer">
        <strong>MindMetric</strong> · Mental Tiredness Prediction ·
        Built with Python, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
