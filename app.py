from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from german_power_demand_forecasting.dataset import default_dataset_path, load_records  # noqa: E402
from german_power_demand_forecasting.model import (  # noqa: E402
    FEATURE_NAMES,
    ForecastScenario,
    build_feature_vector,
    feature_vector,
    load_weights,
    predict,
)


ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "baseline_metrics.json"


@st.cache_data(show_spinner=False)
def load_dataset():
    return load_records(default_dataset_path(PROJECT_ROOT))


@st.cache_data(show_spinner=False)
def load_metrics():
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def format_metric(value: float) -> str:
    return f"{value:,.2f}"


def build_reference_options(records):
    options = []
    for index in range(max(672, len(records) - 14 * 24 * 4), len(records)):
        vector = feature_vector(records, index)
        record = records[index]
        if vector is None or record.load is None:
            continue
        options.append(index)
    return options


def main() -> None:
    st.set_page_config(
        page_title="German Power Demand Forecaster",
        page_icon="⚡",
        layout="wide",
    )
    st.title("German Power Demand Forecaster")
    st.caption("Interactive quarter-hourly load scenario analysis using the trained ridge baseline.")

    if not ARTIFACT_PATH.exists():
        st.error("Baseline artifact is missing. Run `python scripts/train_baseline.py` first.")
        st.stop()

    records = load_dataset()
    metrics = load_metrics()
    weights = load_weights(ARTIFACT_PATH)
    options = build_reference_options(records)
    if not options:
        st.error("No valid forecastable rows were found in the latest dataset window.")
        st.stop()

    latest_record = records[options[-1]]
    sidebar = st.sidebar
    sidebar.header("Scenario Controls")
    selected_index = sidebar.selectbox(
        "Reference timestamp",
        options=options,
        index=len(options) - 1,
        format_func=lambda idx: records[idx].timestamp.isoformat(),
    )

    reference = records[selected_index]
    base_vector = feature_vector(records, selected_index)
    if base_vector is None or reference.load is None:
        st.error("Selected row is not forecastable.")
        st.stop()

    lag_15m = sidebar.number_input(
        "Previous 15-minute load (MW)",
        value=float(base_vector[1]),
        step=100.0,
    )
    lag_24h = sidebar.number_input(
        "Same slot previous day load (MW)",
        value=float(base_vector[1] - base_vector[2]),
        step=100.0,
    )
    lag_7d = sidebar.number_input(
        "Same slot previous week load (MW)",
        value=float(base_vector[1] - base_vector[3]),
        step=100.0,
    )
    solar = sidebar.number_input(
        "Solar forecast (MW)",
        value=float(reference.solar_forecast or 0.0),
        step=50.0,
    )
    wind_offshore = sidebar.number_input(
        "Offshore wind forecast (MW)",
        value=float(reference.wind_offshore_forecast or 0.0),
        step=50.0,
    )
    wind_onshore = sidebar.number_input(
        "Onshore wind forecast (MW)",
        value=float(reference.wind_onshore_forecast or 0.0),
        step=50.0,
    )

    scenario = ForecastScenario(
        timestamp=reference.timestamp,
        lag_15m=lag_15m,
        lag_24h=lag_24h,
        lag_7d=lag_7d,
        solar_forecast=solar,
        wind_offshore_forecast=wind_offshore,
        wind_onshore_forecast=wind_onshore,
    )
    scenario_vector = build_feature_vector(scenario)
    predicted_load = predict(weights, scenario_vector)
    actual_load = reference.load
    delta_vs_actual = predicted_load - actual_load
    delta_vs_recent = predicted_load - latest_record.load if latest_record.load is not None else None

    top_left, top_mid, top_right = st.columns(3)
    top_left.metric("Predicted Load", f"{predicted_load:,.0f} MW")
    top_mid.metric("Actual Load At Reference Time", f"{actual_load:,.0f} MW")
    top_right.metric("Delta vs Actual", f"{delta_vs_actual:,.0f} MW")

    detail_left, detail_mid, detail_right = st.columns(3)
    detail_left.metric(
        "Model Holdout MAE",
        format_metric(metrics["metrics"]["recent_history_ridge"]["mae"]),
    )
    detail_mid.metric(
        "Model Holdout RMSE",
        format_metric(metrics["metrics"]["recent_history_ridge"]["rmse"]),
    )
    detail_right.metric(
        "Latest Window Delta",
        "n/a" if delta_vs_recent is None else f"{delta_vs_recent:,.0f} MW",
    )

    st.subheader("Scenario Summary")
    st.write(
        {
            "reference_timestamp": reference.timestamp.isoformat(),
            "training_window": metrics["training_window"],
            "test_window": metrics["test_window"],
            "holdout_days": metrics["holdout_days"],
            "train_history_days": metrics["train_history_days"],
        }
    )

    scenario_table, weight_table = st.columns([2, 1])
    with scenario_table:
        st.subheader("Editable Inputs")
        st.dataframe(
            [
                {"input": "lag_15m", "value": lag_15m},
                {"input": "lag_24h", "value": lag_24h},
                {"input": "lag_7d", "value": lag_7d},
                {"input": "solar_forecast", "value": solar},
                {"input": "wind_offshore_forecast", "value": wind_offshore},
                {"input": "wind_onshore_forecast", "value": wind_onshore},
            ],
            use_container_width=True,
            hide_index=True,
        )

    with weight_table:
        st.subheader("Model Weights")
        st.dataframe(
            [
                {"feature": name, "weight": metrics["weights"][name]}
                for name in FEATURE_NAMES
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Deployment Notes")
    st.markdown(
        "- Local deployment target: `streamlit run app.py`\n"
        "- Shared artifact file: `artifacts/baseline_metrics.json`\n"
        "- Shared dataset file stays outside the app tree to avoid duplicating the raw CSV"
    )


if __name__ == "__main__":
    main()

