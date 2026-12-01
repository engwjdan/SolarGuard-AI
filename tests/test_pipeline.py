import numpy as np
import pandas as pd

from solarguard.data import clean_dataframe, load_data
from solarguard.modeling import build_supervised_frame, run_experiment


def test_cleaning_replaces_sentinel_and_drops_missing_power():
    raw = pd.DataFrame({
        "measured_on": ["2020-01-01 00:00", "2020-01-01 00:15", "2020-01-01 00:30"],
        "ac_power_inv_30192": [0.0, -1_000_000, 0.2],
        "dc_power_inv_30192": [0.0, 0.1, -1_000_000],
        "temperature_inverter_inv_30192": [20.0, 20.0, 20.0],
    })
    clean = clean_dataframe(raw)
    assert len(clean) == 1
    assert clean.loc[0, "ac_power"] == 0.0
    assert clean.loc[0, "dc_power"] == 0.0
    assert clean.loc[0, "timestamp"] == pd.Timestamp("2020-01-01 00:00")


def test_supervised_samples_are_chronological_and_next_interval_only():
    clean = load_data()
    frame, features = build_supervised_frame(clean)
    assert len(frame) > 8_000
    assert frame["forecast_timestamp"].is_monotonic_increasing
    assert frame["target_gap_minutes"].between(10, 20).all()
    assert "target" not in features
    assert frame[features].notna().all().all()


def test_full_experiment_uses_held_out_chronological_data():
    clean = load_data()
    result = run_experiment(clean)
    assert result.model_name in {"HistGradientBoosting", "ExtraTrees"}
    assert set(result.comparison["model"]) == {"HistGradientBoosting", "ExtraTrees", "Persistence baseline"}
    assert result.predictions["forecast_timestamp"].is_monotonic_increasing
    assert result.split_timestamps["train_end"] < result.split_timestamps["calibration_start"]
    assert result.split_timestamps["calibration_end"] < result.split_timestamps["test_start"]
    assert np.isfinite(result.metrics["mae"])
    assert np.isfinite(result.metrics["rmse"])
    assert result.metrics["test_rows"] == len(result.predictions)
    assert result.threshold > 0
    assert result.predictions["underperformance_alert"].dtype == bool
    night = result.predictions["dc_power"] < 0.5
    assert not result.predictions.loc[night, "telemetry_anomaly"].any()
