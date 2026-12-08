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
LEADERBOARD_PATH = REPORT_DIR / "model_leaderboard.csv"
CHAMPION_INFO_PATH = REPORT_DIR / "champion_model_info.json"
CHAMPION_MODEL_PATH = BASE_DIR / "models" / "champion_model.pkl"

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

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F7FA;
    color: #1E293B;
}

/* Main content */
section[data-testid="stMain"] {
    background-color: #F5F7FA;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EDF1F7;
    border-right: 1px solid #D8E0EA;
}

section[data-testid="stSidebar"] * {
    color: #334155 !important;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #1E293B !important;
    font-weight: 650 !important;
}

/* General text */
p, label, span, div {
    color: inherit;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(30, 41, 59, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #285580 !important;
    font-weight: 700 !important;
}

[data-testid="stMetricDelta"] {
    color: #15803D !important;
}

/* Cards and containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

/* Dataframes and tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
}

[data-testid="stDataFrame"] * {
    color: #1E293B !important;
}

/* Success alerts */
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: #E8F5E9 !important;
    border: 1px solid #B7DFC0 !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] {
    background-color: #F0F4F8 !important;
    border: 1px solid #D8E0EA !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] p {
    color: #334155 !important;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

/* Buttons */
.stButton > button {
    background-color: #E8EEF7 !important;
    color: #234A73 !important;
    border: 1px solid #C7D6E8 !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #D9E5F3 !important;
    border-color: #94B4D5 !important;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    background-color: #315F8C !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #475569 !important;
    background-color: transparent !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #234A73 !important;
    border-bottom: 3px solid #477EAF !important;
    font-weight: 700 !important;
}

/* Radio buttons */
.stRadio label {
    color: #334155 !important;
}

/* Dividers */
hr {
    border-color: #D5DEE8 !important;
}

/* Captions */
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #64748B !important;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #334155 !important;
}

/* Remove dark chart/table containers */
iframe {
    background-color: #FFFFFF;
}

/* App spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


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

    selected_section = st.radio(
        "DASHBOARD",
        [
            "🔮 Prediction",
            "🏆 Models, Ranking & Status",
            "📊 Data Drifting",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="mindmetric_main_navigation",
    )
    page = {
        "🔮 Prediction": "Dashboard",
        "🏆 Models, Ranking & Status": "About Model",
        "📊 Data Drifting": "Model Monitoring",
    }[selected_section]

    st.divider()
    st.markdown("**Project workflow**")
    st.caption("1. Enter work and lifestyle signals\n\n2. Generate a regression estimate\n\n3. Review prediction history\n\n4. Monitor model and input data")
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
        "MindMetric — Mental Tiredness Prediction",
        "Estimate a mental tiredness score from work patterns, sleep, lifestyle and environmental signals. "
        "Explore model performance and monitor changes in incoming data.",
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
    st.subheader("📊 Data Drift Reports — 100 Simulated Batches")

    summary_path = REPORT_DIR / "drift_summary_100.csv"
    reports_path = REPORT_DIR / "drift_reports"

    if summary_path.exists():
        summary = pd.read_csv(summary_path)

        m1, m2 = st.columns(2)
        m1.metric("Total Reports", len(summary))
        m2.metric(
            "Batches With Drift",
            int((summary["status"] == "DRIFT DETECTED").sum()),
        )

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
        )

        selected_report = st.selectbox(
            "Select Drift Report",
            summary["batch_id"].tolist(),
        )

        report_id = int(selected_report.split("_")[1])
        report_file = reports_path / f"drift_report_{report_id:03d}.json"

        with report_file.open("r", encoding="utf-8") as f:
            report = json.load(f)

        st.markdown(f"### {report['batch_id']}")

        st.write("Report Type:", report["report_type"])
        st.write("Overall Status:", report["overall_status"])
        st.write("Features Tested:", report["features_tested"])
        st.write("Drifted Features:", report["drifted_features_count"])

        st.dataframe(
            pd.DataFrame(report["results"]),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Selected Report",
            data=json.dumps(report, indent=4),
            file_name=f"{report['batch_id']}.json",
            mime="application/json",
        )
    else:
        st.warning("Run python -m src.simulation.generate_100_drift_reports first.")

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

    st.subheader("🏆 Models, Ranking & Status")

    if not LEADERBOARD_PATH.exists() or not CHAMPION_INFO_PATH.exists():
        st.warning("Model leaderboard is not available. Run python -m src.training.model_leaderboard first.")
    else:
        leaderboard = pd.read_csv(LEADERBOARD_PATH)

        with CHAMPION_INFO_PATH.open("r", encoding="utf-8") as f:
            champion_info = json.load(f)

        champion_name = champion_info["champion_model"]

        # Champion overview
        st.success(f"🏆 Champion Model: {champion_name}")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Models Evaluated", len(leaderboard))
        c2.metric("Champion CV RMSE", f"{champion_info['cv_rmse']:.3f}")
        c3.metric("Champion MAE", f"{champion_info['test_mae']:.3f}")
        c4.metric("Champion R²", f"{champion_info['test_r2']:.3f}")

        st.markdown("### Model Leaderboard")

        st.dataframe(
            leaderboard.style.format({
                "CV_RMSE": "{:.3f}",
                "Test_MAE": "{:.3f}",
                "Test_RMSE": "{:.3f}",
                "Test_R2": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Model Ranking")

        st.bar_chart(
            leaderboard.set_index("Model")["CV_RMSE"],
            horizontal=True,
        )

        st.markdown("### Champion vs Current Model")

        current_model_name = "Ridge Regression (Existing)"
        current_metrics = {
            "MAE": 4.6606,
            "RMSE": 5.8577,
            "R²": 0.7697,
        }

        champion_metrics = {
            "MAE": champion_info["test_mae"],
            "RMSE": champion_info["test_rmse"],
            "R²": champion_info["test_r2"],
        }

        comparison = pd.DataFrame([
            {
                "Model": current_model_name,
                **current_metrics,
            },
            {
                "Model": champion_name,
                **champion_metrics,
            },
        ])

        st.dataframe(
            comparison.style.format({
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "R²": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Deployment Status")

        c1, c2 = st.columns(2)

        c1.metric("Current Production Model", "Ridge Regression")
        c2.metric("Champion Candidate", champion_name)

        st.info(
            "Champion model is evaluated and saved, but is not automatically deployed. "
            "Review its performance before replacing the current production model."
        )

        if CHAMPION_MODEL_PATH.exists():
            st.success("Champion model artifact exists and is ready for deployment.")

    st.divider()

    st.subheader("How a prediction is generated")
    st.markdown(
        """
        1. A user enters activity, sleep, health and environment information.
        2. The saved scikit-learn pipeline applies its fitted preprocessing.
        3. Ridge Regression generates the estimated mental tiredness score.
        4. The application appends the input and prediction to the local CSV log.
        """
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
