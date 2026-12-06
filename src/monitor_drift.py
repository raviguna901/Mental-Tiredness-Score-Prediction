from email import parser
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
import argparse

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

REFERENCE_PATH = (
    BASE_DIR / "data" / "mental_tiredness_score_prediction_dataset.csv"
)

DEFAULT_CURRENT_PATH = (
    BASE_DIR / "monitoring" / "prediction_logs.csv"
)

REPORT_DIR = BASE_DIR / "reports"

CSV_REPORT = REPORT_DIR / "feature_drift.csv"
JSON_REPORT = REPORT_DIR / "drift_summary.json"
HTML_REPORT = REPORT_DIR / "drift_report.html"

ALPHA = 0.05
MIN_PRODUCTION_RECORDS = 100
MIN_REFERENCE_RECORDS = 100
MIN_CATEGORY_COUNT = 10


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

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================================
# BENJAMINI-HOCHBERG CORRECTION
# =====================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    count = len(p_values)

    if count == 0:
        return np.array([])

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted = sorted_p * count / np.arange(1, count + 1)

    # Enforce monotonic adjusted p-values
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(count)
    result[order] = adjusted

    return result


# =====================================================
# NUMERICAL FEATURE DRIFT - KS TEST
# =====================================================

def get_drift_severity(effect_size):
    if effect_size < 0.10:
        return "Low"
    elif effect_size < 0.20:
        return "Moderate"
    elif effect_size < 0.30:
        return "High"
    return "Very High"

def numerical_drift(reference, current, feature):

    ref = pd.to_numeric(
        reference[feature],
        errors="coerce"
    ).dropna()

    cur = pd.to_numeric(
        current[feature],
        errors="coerce"
    ).dropna()

    if len(ref) < MIN_REFERENCE_RECORDS:
        return {
            "feature": feature,
            "feature_type": "numerical",
            "method": "KS test",
            "reference_count": len(ref),
            "production_count": len(cur),
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "drift_detected": None,
            "status": "Not evaluated",
            "reason": "Insufficient reference observations",
        }

    if len(cur) < MIN_PRODUCTION_RECORDS:
        return {
            "feature": feature,
            "feature_type": "numerical",
            "method": "KS test",
            "reference_count": len(ref),
            "production_count": len(cur),
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "drift_detected": None,
            "status": "Not evaluated",
            "reason": "Insufficient production observations",
        }

    if ref.nunique() < 2 or cur.nunique() < 2:
        return {
            "feature": feature,
            "feature_type": "numerical",
            "method": "KS test",
            "reference_count": len(ref),
            "production_count": len(cur),
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "drift_detected": None,
            "status": "Not evaluated",
            "reason": "Feature has insufficient variation",
        }

    statistic, p_value = ks_2samp(
        ref,
        cur,
        alternative="two-sided",
        method="auto",
    )

    return {
        "feature": feature,
        "feature_type": "numerical",
        "method": "KS test",
        "reference_count": len(ref),
        "production_count": len(cur),
        "statistic": float(statistic),
        "effect_size": float(statistic),
        "severity": get_drift_severity(float(statistic)),
        "p_value": float(p_value),
        "adjusted_p_value": None,
        "drift_detected": None,
        "status": "Pending correction",
        "reason": "",
    }


# =====================================================
# CATEGORICAL FEATURE DRIFT - CHI-SQUARE TEST
# =====================================================

def categorical_drift(reference, current, feature):

    ref = reference[feature].dropna().astype(str)
    cur = current[feature].dropna().astype(str)

    if len(ref) < MIN_REFERENCE_RECORDS:
        reason = "Insufficient reference observations"

    elif len(cur) < MIN_PRODUCTION_RECORDS:
        reason = "Insufficient production observations"

    else:
        reason = ""

    if reason:
        return {
            "feature": feature,
            "feature_type": "categorical",
            "method": "Chi-square test",
            "reference_count": len(ref),
            "production_count": len(cur),
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "drift_detected": None,
            "status": "Not evaluated",
            "reason": reason,
        }

    # Combine categories with very low total frequency
    combined = pd.concat([ref, cur])

    counts = combined.value_counts()

    rare_categories = counts[
        counts < MIN_CATEGORY_COUNT
    ].index

    ref = ref.where(~ref.isin(rare_categories), "OTHER")
    cur = cur.where(~cur.isin(rare_categories), "OTHER")

    # Construct a 2 x N contingency table
    table = pd.DataFrame({
        "reference": ref.value_counts(),
        "production": cur.value_counts(),
    }).fillna(0)

    table = table.T

    # Chi-square requires at least two categories
    if table.shape[1] < 2:
        reason = "Insufficient categorical variation"

    else:
        chi2, p_value, dof, expected = chi2_contingency(
            table,
            correction=False,
        )

        # Avoid relying on an inaccurate chi-square approximation
        if (expected < 5).any():
            reason = (
                "Expected category counts are too small "
                "for a reliable chi-square approximation"
            )
        else:
            return {
                "feature": feature,
                "feature_type": "categorical",
                "method": "Chi-square test",
                "reference_count": len(ref),
                "production_count": len(cur),
                "statistic": float(chi2),
                "effect_size": float(
    np.sqrt(
        chi2 / (
            table.to_numpy().sum()
            * min(table.shape[0] - 1, table.shape[1] - 1)
        )
    )
),
"severity": get_drift_severity(
    float(
        np.sqrt(
            chi2 / (
                table.to_numpy().sum()
                * min(table.shape[0] - 1, table.shape[1] - 1)
            )
        )
    )
),
                "p_value": float(p_value),
                "adjusted_p_value": None,
                "drift_detected": None,
                "status": "Pending correction",
                "reason": "",
            }

    return {
        "feature": feature,
        "feature_type": "categorical",
        "method": "Chi-square test",
        "reference_count": len(ref),
        "production_count": len(cur),
        "statistic": None,
        "p_value": None,
        "adjusted_p_value": None,
        "drift_detected": None,
        "status": "Not evaluated",
        "reason": reason,
    }


# =====================================================
# HTML REPORT
# =====================================================


def generate_html_report(results, summary):
    import html

    table_html = results.to_html(
        index=False,
        border=0,
        classes="drift-table",
        na_rep="N/A",
        escape=True
    )

    total = summary["total_features"]
    drifted = summary["drifted_features"]
    tested = summary["features_tested"]
    percentage = (drifted / tested * 100) if tested else 0

    status = summary["status"]
    status_class = (
        "danger" if drifted > 0 else "success"
    )

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>MindMetric | Drift Monitoring</title>

        <style>
            * {{ box-sizing: border-box; }}

            body {{
                margin: 0;
                padding: 35px;
                font-family: Arial, sans-serif;
                background: #f3f5f9;
                color: #172033;
            }}

            .container {{
                max-width: 1250px;
                margin: auto;
            }}

            h1 {{ margin-bottom: 8px; }}

            .subtitle {{
                color: #64748b;
                margin-bottom: 25px;
            }}

            .banner {{
                padding: 16px;
                border-radius: 10px;
                margin-bottom: 25px;
                font-weight: bold;
            }}

            .danger {{
                background: #fee2e2;
                color: #991b1b;
            }}

            .success {{
                background: #dcfce7;
                color: #166534;
            }}

            .grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 18px;
                margin-bottom: 25px;
            }}

            .card {{
                background: white;
                padding: 22px;
                border-radius: 12px;
                box-shadow: 0 2px 10px #00000008;
            }}

            .metric {{
                font-size: 30px;
                font-weight: bold;
                margin-top: 12px;
            }}

            .muted {{
                color: #64748b;
                font-size: 13px;
            }}

            .section {{
                background: white;
                padding: 25px;
                border-radius: 12px;
                margin-bottom: 25px;
                overflow-x: auto;
            }}

            .progress {{
                height: 12px;
                background: #e2e8f0;
                border-radius: 20px;
                overflow: hidden;
                margin-top: 15px;
            }}

            .progress-bar {{
                height: 100%;
                width: {percentage:.2f}%;
                background: #dc5555;
            }}

            table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 13px;
                white-space: nowrap;
            }}

            th {{
                background: #172f55;
                color: white;
                padding: 13px;
                text-align: left;
            }}

            td {{
                padding: 12px;
                border-bottom: 1px solid #e5e7eb;
            }}

            tr:hover {{ background: #f8fafc; }}

            .footer {{
                text-align: center;
                color: #64748b;
                padding: 20px;
                font-size: 13px;
            }}

            @media(max-width: 800px) {{
                .grid {{ grid-template-columns: repeat(2, 1fr); }}
                body {{ padding: 15px; }}
            }}

            @media(max-width: 450px) {{
                .grid {{ grid-template-columns: 1fr; }}
            }}
        </style>
    </head>

    <body>
    <div class="container">

        <h1>MindMetric</h1>
        <p class="subtitle">
            Statistical Data Drift Monitoring Dashboard
        </p>

        <div class="banner {status_class}">
            Overall Status: {html.escape(status)}
        </div>

        <div class="grid">

            <div class="card">
                <div class="muted">Reference Records</div>
                <div class="metric">{summary['reference_records']:,}</div>
            </div>

            <div class="card">
                <div class="muted">Current Records</div>
                <div class="metric">{summary['production_records']:,}</div>
            </div>

            <div class="card">
                <div class="muted">Features Tested</div>
                <div class="metric">{tested}/{total}</div>
            </div>

            <div class="card">
                <div class="muted">Drifted Features</div>
                <div class="metric">{drifted}</div>
            </div>

        </div>

        <div class="section">
            <h2>Drift Overview</h2>

            <h3>{percentage:.1f}% of tested features flagged</h3>

            <div class="progress">
                <div class="progress-bar"></div>
            </div>

            <p class="muted">
                Significance level: {summary['significance_level']}
                | Correction: {html.escape(summary['correction'])}
            </p>
        </div>

        <div class="section">
            <h2>Feature-Level Analysis</h2>
            {table_html}
        </div>

        <div class="section">
            <h2>Interpretation</h2>
            <p>
                Numerical features were evaluated using the
                Kolmogorov-Smirnov test.
            </p>
            <p>
                Categorical features were evaluated using the
                Chi-square test.
            </p>
            <p>
                Benjamini-Hochberg correction was applied to
                control the false discovery rate.
            </p>
            <p>
                This report measures feature distribution changes.
                It does not establish model performance degradation.
            </p>
            <strong>Data source: Statistical drift experiment.
            Synthetic records must not be represented as genuine
            production observations.</strong>
        </div>

        <div class="footer">
            MindMetric | Data Drift Monitoring
        </div>

    </div>
    </body>
    </html>
    """

    HTML_REPORT.write_text(html_content, encoding="utf-8")



# =====================================================
# MAIN
# =====================================================

def main():
    parser = argparse.ArgumentParser(
        description="Statistical data drift monitoring"
    )

    parser.add_argument(
        "--current",
        type=Path,
        default=DEFAULT_CURRENT_PATH,
        help="Path to current prediction logs",
    )

    args = parser.parse_args()
    current_path = args.current

    if not current_path.is_absolute():
        current_path = BASE_DIR / current_path

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nMINDMETRIC DATA DRIFT MONITORING")
    print("=" * 45)

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(REFERENCE_PATH)

    if not current_path.exists():
        raise FileNotFoundError(
            f"Production prediction log not found: {current_path}"
        )

    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(current_path)

    missing_reference = [
        col for col in FEATURES if col not in reference.columns
    ]

    missing_current = [
        col for col in FEATURES if col not in current.columns
    ]

    if missing_reference or missing_current:
        raise ValueError(
            f"Missing reference columns: {missing_reference}\n"
            f"Missing production columns: {missing_current}"
        )

    reference = reference[FEATURES].copy()
    current = current[FEATURES].copy()

    print("Reference records:", len(reference))
    print("Production records:", len(current))

    results = []

    # Insufficient data: do not perform statistical tests
    if (
        len(reference) < MIN_REFERENCE_RECORDS
        or len(current) < MIN_PRODUCTION_RECORDS
    ):

        reason = (
            f"At least {MIN_PRODUCTION_RECORDS} production records "
            f"and {MIN_REFERENCE_RECORDS} reference records are required."
        )

        print("\nMONITORING NOT EVALUATED")
        print(reason)

        for feature in NUMERIC_FEATURES:
            results.append({
                "feature": feature,
                "feature_type": "numerical",
                "method": "KS test",
                "reference_count": len(reference),
                "production_count": len(current),
                "statistic": None,
                "p_value": None,
                "adjusted_p_value": None,
                "drift_detected": None,
                "status": "Not evaluated",
                "reason": reason,
            })

        for feature in CATEGORICAL_FEATURES:
            results.append({
                "feature": feature,
                "feature_type": "categorical",
                "method": "Chi-square test",
                "reference_count": len(reference),
                "production_count": len(current),
                "statistic": None,
                "p_value": None,
                "adjusted_p_value": None,
                "drift_detected": None,
                "status": "Not evaluated",
                "reason": reason,
            })

    else:

        # Run numerical tests
        for feature in NUMERIC_FEATURES:

            result = numerical_drift(
                reference,
                current,
                feature,
            )

            results.append(result)

        # Run categorical tests
        for feature in CATEGORICAL_FEATURES:

            result = categorical_drift(
                reference,
                current,
                feature,
            )

            results.append(result)

        # Apply BH correction to all valid p-values
        valid_indices = [
            index
            for index, result in enumerate(results)
            if result["p_value"] is not None
        ]

        p_values = [
            results[index]["p_value"]
            for index in valid_indices
        ]

        adjusted_values = benjamini_hochberg(p_values)

        for index, adjusted_p in zip(
            valid_indices,
            adjusted_values,
        ):

            detected = adjusted_p < ALPHA

            results[index]["adjusted_p_value"] = float(adjusted_p)

            results[index]["drift_detected"] = bool(detected)

            results[index]["status"] = (
                "Drift detected"
                if detected
                else "No drift"
            )

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Generate drift alerts
    if "severity" in results_df.columns:
        alerts = results_df[
        (results_df["drift_detected"] == True) &
        (results_df["severity"].isin(["Moderate", "High", "Very High"]))
    ].copy()
    else:
        alerts = results_df[
        results_df["drift_detected"] == True
    ].copy()

    alert_records = []

    for _, row in alerts.iterrows():
        alert_records.append({
            "feature": row["feature"],
            "method": row["method"],
            "effect_size": float(row["effect_size"]),
            "severity": row["severity"],
            "adjusted_p_value": float(row["adjusted_p_value"]),
            "message": (
                f"Drift detected in {row['feature']} "
                f"with {row['severity']} severity"
            )
        })

    alert_path = REPORT_DIR / "drift_alerts.json"

    alert_path.write_text(
        json.dumps({
            "alert_count": len(alert_records),
            "alerts": alert_records
        }, indent=4),
        encoding="utf-8"
    )

    print("\nDRIFT ALERTS:", len(alert_records))
    for alert in alert_records:
        print(f"[{alert['severity']}] {alert['message']}")

    evaluated = results_df[
        results_df["adjusted_p_value"].notna()
    ]

    drifted = evaluated[
        evaluated["drift_detected"] == True
    ]

    features_tested = len(evaluated)
    drifted_features = len(drifted)

    if features_tested == 0:
        overall_status = "Insufficient data - not evaluated"

    elif drifted_features > 0:
        overall_status = "Drift detected"

    else:
        overall_status = "No statistically significant drift detected"

    summary = {
        "reference_records": int(len(reference)),
        "production_records": int(len(current)),
        "total_features": len(FEATURES),
        "features_tested": int(features_tested),
        "drifted_features": int(drifted_features),
        "significance_level": ALPHA,
        "correction": "Benjamini-Hochberg",
        "status": overall_status,
        "minimum_production_records": MIN_PRODUCTION_RECORDS,
    }

    # Save reports
    results_df.to_csv(CSV_REPORT, index=False)

    JSON_REPORT.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    generate_html_report(results_df, summary)

    # Console output
    print("\nDRIFT MONITORING RESULTS")
    print("=" * 45)

    display_columns = [
        "feature",
        "method",
        "statistic",
        "effect_size",
        "severity",
        "p_value",
        "adjusted_p_value",
        "status",
    ]

    for column in display_columns:
        if column not in results_df.columns:
            results_df[column] = None

    print(results_df[display_columns].to_string(index=False))

    print("\nOverall status:", overall_status)
    print("Features tested:", features_tested)
    print("Drifted features:", drifted_features)

    print("\nReports generated:")
    print(CSV_REPORT)
    print(JSON_REPORT)
    print(HTML_REPORT)


if __name__ == "__main__":
    main()
