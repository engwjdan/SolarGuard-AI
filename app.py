"""Run locally with: streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from solarguard.data import DEFAULT_DATA_PATH, load_data, quality_report
from solarguard.modeling import run_experiment

st.set_page_config(page_title="SolarGuard AI", page_icon="☀", layout="wide")
st.markdown("<style>.block-container{max-width:1250px;padding-top:2rem}.stMetric{background:#f5f8fa;padding:14px;border-radius:10px}</style>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the chronological SolarGuard experiment…")
def load_experiment(path: str):
    raw = __import__("pandas").read_csv(path)
    cleaned = load_data(path)
    result = run_experiment(cleaned)
    return raw, cleaned, result

st.title("SolarGuard AI")
st.caption("Short-horizon PV forecasting · underperformance review · PVDAQ system 14511")
try:
    raw, data, experiment = load_experiment(str(DEFAULT_DATA_PATH))
except Exception as exc:
    st.error(f"Could not load the bundled PVDAQ sample: {exc}")
    st.stop()

quality = quality_report(raw, data)
metrics = experiment.metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Holdout MAE", f"{metrics['mae']:.3f}", help="In the measurement units published by PVDAQ")
m2.metric("Holdout RMSE", f"{metrics['rmse']:.3f}")
m3.metric("Daylight MAE", f"{metrics['daylight_mae']:.3f}")
m4.metric("Review flags", f"{int(metrics['underperformance_alerts'])}", help="Calibrated forecast shortfall flags; not confirmed faults")

with st.sidebar:
    st.subheader("System & method")
    st.write("System 14511 · 16.08 kW DC nameplate")
    st.write(f"Local timestamps: {quality['start'][:10]} → {quality['end'][:10]}")
    st.write(f"Clean records: {quality['clean_rows']:,} / {quality['raw_rows']:,}")
    st.write(f"Median interval: {quality['median_interval_minutes']:.1f} min")
    st.write(f"Selected model: {experiment.model_name}")
    st.write("60% train · 20% calibration · 20% chronological holdout")
    st.caption("No weather or irradiance channel is present in this sample. An alert is an investigation cue, not a fault diagnosis.")

forecast_tab, alerts_tab, validation_tab, data_tab = st.tabs(["Forecast", "Review flags", "Model validation", "Data & limitations"])
with forecast_tab:
    chart = experiment.predictions.copy()
    chart = chart[chart["dc_power"] >= 0.5].copy()
    chart = chart.rename(columns={
        "forecast_timestamp": "Local timestamp", "actual_ac_power": "Observed AC power",
        "predicted_ac_power": f"{experiment.model_name} forecast", "persistence_prediction": "Persistence baseline",
    })
    st.line_chart(chart.set_index("Local timestamp")[["Observed AC power", f"{experiment.model_name} forecast", "Persistence baseline"]], height=360)
    st.caption("The plotted values use PVDAQ's published channel units. The target is the next recorded sample, typically about 15 minutes ahead.")

with alerts_tab:
    st.write(f"The underperformance cutoff was calibrated on {experiment.calibration_rows:,} earlier observations; the 99th percentile of positive daylight residuals is used, with a small numerical floor. Cutoff: **{experiment.threshold:.3f} source units**.")
    alerts = experiment.predictions[
        experiment.predictions["underperformance_alert"] | experiment.predictions["telemetry_anomaly"]
    ].copy()
    if alerts.empty:
        st.success("No review flags were produced in this holdout period under the current thresholds.")
    else:
        st.dataframe(alerts.sort_values("forecast_timestamp", ascending=False), width="stretch", hide_index=True)
        st.download_button("Download review flags as CSV", alerts.to_csv(index=False).encode("utf-8"),
                           file_name="solarguard_review_flags.csv", mime="text/csv")
    st.info("Underperformance flags indicate output below the model's expectation when DC power is present. Isolation Forest flags indicate unusual telemetry combinations. Neither is a diagnosis; inspect the site and sensors before acting.")

with validation_tab:
    st.dataframe(experiment.comparison.round(4), width="stretch", hide_index=True)
    st.write("Models were compared by three-fold expanding-window validation inside the earliest 60% training block. The final 20% was not used to choose models or calibrate alerts.")
    st.json({"model": experiment.model_name, "holdout_metrics": metrics, "time_splits": experiment.split_timestamps})

with data_tab:
    st.write("The bundled sample comes from NREL's public PVDAQ dataset through OEDI. Invalid `-1000000` sensor sentinels are converted to missing values; rows missing AC/DC power are excluded. Timestamps remain naive local timestamps exactly as recorded.")
    st.write("Selected system: 14511 (`PVDB_0022F20139C6`), 16.08 kW DC nameplate, America/Los_Angeles. The selected subset has inverter telemetry but no irradiance/weather measurements.")
    st.warning("An observed residual or multivariate outlier may reflect cloud transients, data gaps, sensor behavior, clipping, or equipment conditions. This project cannot distinguish causes and does not claim fault diagnosis or weather-normalized availability.")
    st.markdown("Data citation: Deline et al. (2021), [PVDAQ Public Datasets](https://doi.org/10.25984/1846021), OEDI. Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `data/README.md` for provenance.")
