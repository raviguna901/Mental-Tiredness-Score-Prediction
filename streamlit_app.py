from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mental_tiredness_model.pkl"
DATA_PATH = BASE_DIR / "data" / "mental_tiredness_score_prediction_dataset.csv"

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

CATEGORICAL_FEATURES = [
    "mood",
    "work_type",
    "work_environment",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MindMetric | Mental Tiredness AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 0%, #14294b 0%, transparent 35%),
            linear-gradient(135deg, #080f1d, #101b2e);
        color: #edf3ff;
    }

    [data-testid="stSidebar"] {
        background: #0b1424;
        border-right: 1px solid #263752;
    }

    [data-testid="stSidebar"] * {
        color: #dce8fa;
    }

    .main .block-container {
        max-width: 1250px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 30px;
        border: 1px solid #2b4364;
        border-radius: 22px;
        background: linear-gradient(120deg, #142947, #17243c);
        margin-bottom: 25px;
        animation: fadeIn 0.7s ease;
    }

    .hero h1 {
        font-size: 38px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 8px;
    }

    .hero p {
        color: #b6c8e4;
        font-size: 15px;
    }

    .eyebrow {
        color: #63b3ff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .section-title {
        font-size: 21px;
        font-weight: 700;
        color: #e9f1ff;
        margin: 15px 0;
    }

    .result-card {
        background: linear-gradient(135deg, #123d58, #15304e);
        border: 1px solid #3288bd;
        border-radius: 22px;
        padding: 30px;
        text-align: center;
        animation: fadeIn 0.6s ease;
    }

    .result-number {
        font-size: 55px;
        font-weight: 800;
        color: #70c8ff;
        margin: 10px 0;
    }

    .result-label {
        font-size: 14px;
        color: #c1d8ed;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #1679d5, #36a9ed);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 20px;
        font-weight: 700;
        transition: all 0.25s ease;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 22px #168de955;
        border: none;
        color: white;
    }

    div[data-testid="stMetric"] {
        background: #14233a;
        border: 1px solid #2b4364;
        padding: 18px;
        border-radius: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a9c2df;
    }

    div[data-testid="stMetricValue"] {
        color: #70c8ff;
    }

    .stTabs [data-baseweb="tab"] {
        color: #b8cbe5;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        color: #65baff !important;
    }

    label {
        color: #dce8fa !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #172943;
    }

    hr {
        border-color: #293d58;
    }

    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(12px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODEL AND DATASET
# =========================================================

@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_dataset(data_path: str):
    return pd.read_csv(data_path)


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
    st.error("Unable to load the model or dataset.")
    st.exception(error)
    st.stop()

missing_columns = [
    column
    for column in ALL_FEATURES + [TARGET]
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing required dataset columns: {missing_columns}")
    st.stop()

# Ensure numeric columns are actually numeric before using slider ranges.
for column in NUMERIC_FEATURES + [TARGET]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

invalid_numeric_columns = [
    column
    for column in NUMERIC_FEATURES
    if df[column].dropna().empty
]

if invalid_numeric_columns:
    st.error(
        "These numeric columns contain no usable numeric values: "
        f"{invalid_numeric_columns}"
    )
    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "last_input" not in st.session_state:
    st.session_state.last_input = None


# =========================================================
# INPUT HELPERS
# =========================================================

def add_numeric_slider(feature: str):
    """Create a slider using the observed range and median of a dataset column."""
    series = df[feature].dropna()

    if series.empty:
        st.warning(f"No valid values available for {feature}.")
        return 0.0

    minimum = float(series.min())
    maximum = float(series.max())
    default = float(series.median())

    if minimum == maximum:
        return st.number_input(
            feature.replace("_", " ").title(),
            value=default,
            key=f"input_{feature}",
        )

    is_integer = (
        pd.api.types.is_integer_dtype(series.dtype)
        or (
            (series % 1 == 0).all()
            and minimum.is_integer()
            and maximum.is_integer()
        )
    )

    step = 1.0 if is_integer else max((maximum - minimum) / 100, 0.01)

    return st.slider(
        feature.replace("_", " ").title(),
        min_value=minimum,
        max_value=maximum,
        value=min(max(default, minimum), maximum),
        step=step,
        key=f"input_{feature}",
    )


def add_categorical_selectbox(feature: str):
    categories = sorted(
        df[feature].dropna().astype(str).unique().tolist()
    )

    if not categories:
        st.warning(f"No categories available for {feature}.")
        return None

    return st.selectbox(
        feature.replace("_", " ").title(),
        options=categories,
        key=f"input_{feature}",
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 🧠 MindMetric")
    st.caption("AI-powered mental tiredness estimation")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Prediction History", "About Model"],
    )

    st.divider()
    st.markdown("### MODEL INFORMATION")
    st.write("**Algorithm:** Ridge Regression")
    st.write(f"**Input features:** {len(ALL_FEATURES)}")
    st.write("**Training samples:** 12,000")
    st.divider()
    st.caption("Mental Tiredness Prediction Project")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">INTELLIGENCE • WELLNESS • INSIGHTS</div>
            <h1>Understand Your Mental Load.</h1>
            <p>
                Analyze your daily activities, sleep, workload and environment
                to estimate your mental tiredness score.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", f"{len(df):,}")
    col2.metric("Model Features", len(ALL_FEATURES))
    col3.metric("Model", "Ridge Regression")

    st.divider()
    st.markdown(
        '<div class="section-title">⚡ Enter Your Daily Information</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):

        tab1, tab2, tab3 = st.tabs(
            [
                "📊 Daily Activity",
                "😴 Sleep & Health",
                "🌍 Work Environment",
            ]
        )

        numeric_inputs = {}
        categorical_inputs = {}

        with tab1:
            st.markdown("#### Daily activity metrics")
            col1, col2 = st.columns(2)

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
                with (col1 if index % 2 == 0 else col2):
                    numeric_inputs[feature] = add_numeric_slider(feature)

        with tab2:
            st.markdown("#### Sleep and health metrics")
            col1, col2 = st.columns(2)

            health_features = [
                "sleep_hours",
                "deep_sleep_pct",
                "hydration_l",
                "break_frequency",
            ]

            for index, feature in enumerate(health_features):
                with (col1 if index % 2 == 0 else col2):
                    numeric_inputs[feature] = add_numeric_slider(feature)

        with tab3:
            st.markdown("#### Work and environmental metrics")
            col1, col2 = st.columns(2)

            environment_features = [
                "noise_level_db",
                "temperature_c",
                "workload_score",
            ]

            for index, feature in enumerate(environment_features):
                with (col1 if index % 2 == 0 else col2):
                    numeric_inputs[feature] = add_numeric_slider(feature)

            st.markdown("#### Personal and work details")
            col1, col2, col3 = st.columns(3)

            for column, feature in zip(
                [col1, col2, col3],
                CATEGORICAL_FEATURES,
            ):
                with column:
                    categorical_inputs[feature] = add_categorical_selectbox(feature)

        st.divider()

        submitted = st.form_submit_button(
            "✨ Generate Prediction",
            width="stretch",
        )

    # =====================================================
    # PREDICTION RESULT
    # =====================================================

    if submitted:
        input_data = {
            **numeric_inputs,
            **categorical_inputs,
        }

        # Build the input DataFrame in the exact feature order used for training.
        input_df = pd.DataFrame(
            [[input_data[feature] for feature in ALL_FEATURES]],
            columns=ALL_FEATURES,
        )

        try:
            prediction = float(model.predict(input_df)[0])

            st.session_state.last_prediction = prediction
            st.session_state.last_input = input_df.copy()

            st.session_state.history.append(
                {
                    "Prediction": prediction,
                    "Time": pd.Timestamp.now().strftime("%H:%M:%S"),
                }
            )

            st.divider()
            st.markdown(
                '<div class="section-title">🎯 Your Prediction Result</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        ESTIMATED MENTAL TIREDNESS SCORE
                    </div>
                    <div class="result-number">{prediction:.2f}</div>
                    <div class="result-label">
                        Predicted by your trained Ridge Regression model
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.info(
                "This score is a model estimate, not a medical diagnosis. "
                "It should not be interpreted as a clinical risk category."
            )

            st.markdown("#### Input summary")

            display_df = pd.DataFrame(
                {
                    "Feature": input_df.columns.astype(str),
                    "Your Input": input_df.iloc[0].map(str).values,
                }
            )

            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True,
            )

        except Exception as error:
            st.error("Prediction failed.")
            st.exception(error)


# =========================================================
# PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">YOUR ACTIVITY</div>
            <h1>Prediction History</h1>
            <p>Review the predictions generated during this session.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)

        st.metric("Total Predictions", len(history_df))

        st.line_chart(
            history_df["Prediction"],
            y_label="Predicted score",
            x_label="Prediction number",
        )

        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.last_prediction = None
            st.session_state.last_input = None
            st.rerun()

        st.caption(
            "History is stored only in the current Streamlit session. "
            "It is cleared when the session is reset."
        )

    else:
        st.info(
            "No predictions yet. Generate a prediction from the Dashboard."
        )


# =========================================================
# ABOUT MODEL
# =========================================================

elif page == "About Model":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">PROJECT INFORMATION</div>
            <h1>About MindMetric</h1>
            <p>Machine learning-based mental tiredness score prediction.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Model details")

    st.write(
        """
        This application uses a trained Ridge Regression pipeline.

        The pipeline includes:
        - StandardScaler for numerical features.
        - OneHotEncoder for categorical features.
        - Ridge Regression for score prediction.

        The saved pipeline performs preprocessing automatically.
        The application does not retrain the model.
        """
    )

    st.markdown("### Model evaluation")

    col1, col2, col3 = st.columns(3)
    col1.metric("Test MAE", "4.66")
    col2.metric("Test RMSE", "5.86")
    col3.metric("Test R²", "76.97%")

    st.caption(
        "Metrics are from the held-out test evaluation completed "
        "during model development."
    )

    st.markdown("### Dataset overview")
    st.write(f"Dataset records: {len(df):,}")
    st.write(f"Input features: {len(ALL_FEATURES)}")
    st.write(f"Target variable: {TARGET}")

    st.dataframe(
        df.head(5),
        width="stretch",
        hide_index=True,
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8fa8c5; padding:15px;">
        MindMetric • Mental Tiredness Prediction • Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)
