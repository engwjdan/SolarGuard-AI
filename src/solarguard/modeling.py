"""Leakage-aware forecasting and review-oriented anomaly flags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

BASE_FEATURES = ["ac_power_now", "dc_power_now", "inverter_temp_now", "dc_voltage_now", "ac_voltage_now",
                 "dc_current_now", "ac_current_now", "frequency_now", "ac_power_lag_1", "ac_power_lag_4",
                 "dc_power_lag_1", "dc_power_lag_4", "hour_sin", "hour_cos", "year_day_sin", "year_day_cos"]
SENSOR_FEATURES = ["ac_power_now", "dc_power_now", "inverter_temp_now", "dc_voltage_now", "dc_current_now",
                   "ac_voltage_now", "ac_current_now", "frequency_now"]


@dataclass
class Experiment:
    """A trained holdout experiment with its forecast table and metadata."""
    comparison: pd.DataFrame
    predictions: pd.DataFrame
    selected_model: Any
    model_name: str
    features: list[str]
    threshold: float
    calibration_rows: int
    split_timestamps: dict[str, str]
    metrics: dict[str, float]


def build_supervised_frame(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create next-record labels; retain only clean, near-15-minute sequences."""
    df = data.sort_values("timestamp", kind="stable").reset_index(drop=True).copy()
    if len(df) < 100:
        raise ValueError("At least 100 cleaned records are needed to create a time-aware sample")

    source_to_feature = {
        "ac_power": "ac_power_now", "dc_power": "dc_power_now", "inverter_temp": "inverter_temp_now",
        "dc_voltage": "dc_voltage_now", "ac_voltage": "ac_voltage_now", "dc_current": "dc_current_now",
        "ac_current": "ac_current_now", "frequency": "frequency_now",
    }
    for source, feature in source_to_feature.items():
        if source not in df:
            df[source] = np.nan
        df[feature] = df[source]

    for source in ("ac_power", "dc_power"):
        df[f"{source}_lag_1"] = df[source].shift(1)
        df[f"{source}_lag_4"] = df[source].shift(4)
    df["ac_power_lag_1"] = df["ac_power_lag_1"]
    df["ac_power_lag_4"] = df["ac_power_lag_4"]
    df["dc_power_lag_1"] = df["dc_power_lag_1"]
    df["dc_power_lag_4"] = df["dc_power_lag_4"]

    gaps = df["timestamp"].diff().dt.total_seconds().div(60)
    contiguous = pd.Series(True, index=df.index)
    for offset in range(4):
        gap = gaps.shift(offset)
        contiguous &= gap.between(10, 20, inclusive="both")

    next_gap = (df["timestamp"].shift(-1) - df["timestamp"]).dt.total_seconds().div(60)
    df["target"] = df["ac_power"].shift(-1)
    df["forecast_timestamp"] = df["timestamp"].shift(-1)
    next_local = df["timestamp"] + pd.Timedelta(minutes=15)
    hour = next_local.dt.hour + next_local.dt.minute / 60
    day = next_local.dt.strftime("%j").astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["year_day_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["year_day_cos"] = np.cos(2 * np.pi * day / 365.25)
    df["target_gap_minutes"] = next_gap

    features = [column for column in BASE_FEATURES if column in df.columns]
    valid = contiguous & next_gap.between(10, 20, inclusive="both")
    valid &= df["target"].notna()
    valid &= df[features].notna().all(axis=1)
    valid &= df["forecast_timestamp"].notna()
    frame = df.loc[valid, ["timestamp", "forecast_timestamp", "target", "target_gap_minutes", *features]].reset_index(drop=True)
    frame["target"] = frame["target"].astype(float)
    return frame, features


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
    }


def run_experiment(data: pd.DataFrame) -> Experiment:
    """Run chronological train/calibration/test splits and fit detection layers."""
    frame, features = build_supervised_frame(data)
    n = len(frame)
    train_end, calibration_end = int(n * 0.60), int(n * 0.80)
    if train_end < 200 or calibration_end <= train_end or n - calibration_end < 100:
        raise ValueError(f"Not enough valid samples for time-aware splits (n={n})")

    train = frame.iloc[:train_end]
    calibration = frame.iloc[train_end:calibration_end]
    test = frame.iloc[calibration_end:]
    X_train, y_train = train[features], train["target"].to_numpy()
    X_cal, y_cal = calibration[features], calibration["target"].to_numpy()
    X_test, y_test = test[features], test["target"].to_numpy()

    candidates = {
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=160, learning_rate=0.07, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=180, min_samples_leaf=3, max_features=0.9, n_jobs=-1, random_state=42,
        ),
    }
    splitter = TimeSeriesSplit(n_splits=3)
    cv_scores: dict[str, list[float]] = {name: [] for name in candidates}
    baseline_scores: list[float] = []
    for fit_indices, val_indices in splitter.split(X_train):
        X_fit, X_val = X_train.iloc[fit_indices], X_train.iloc[val_indices]
        y_fit, y_val = y_train[fit_indices], y_train[val_indices]
        baseline_scores.append(float(mean_absolute_error(y_val, X_val["ac_power_now"])))
        for name, estimator in candidates.items():
            model = clone(estimator).fit(X_fit, y_fit)
            cv_scores[name].append(float(mean_absolute_error(y_val, model.predict(X_val))))

    model_name = min(candidates, key=lambda name: np.mean(cv_scores[name]))
    selected = clone(candidates[model_name]).fit(X_train, y_train)
    cal_pred = selected.predict(X_cal)
    daylight_cal = calibration["dc_power_now"].to_numpy() >= 0.5
    positive_residual = (cal_pred - y_cal)[daylight_cal]
    positive_residual = positive_residual[positive_residual > 0]
    if len(positive_residual) == 0:
        threshold = float("inf")
    else:
        threshold = max(0.05, float(np.quantile(positive_residual, 0.99)))

    model_test_pred = selected.predict(X_test)
    baseline_pred = X_test["ac_power_now"].to_numpy()
    comparison_rows = []
    all_test_preds: dict[str, np.ndarray] = {model_name: model_test_pred, "Persistence baseline": baseline_pred}
    for name in candidates:
        model = selected if name == model_name else clone(candidates[name]).fit(X_train, y_train)
        prediction = model_test_pred if name == model_name else model.predict(X_test)
        all_test_preds[name] = prediction
        row = {"model": name, "cv_mae_mean": float(np.mean(cv_scores[name])),
               "cv_mae_std": float(np.std(cv_scores[name])), **_metrics(y_test, prediction)}
        daylight = test["dc_power_now"].to_numpy() >= 0.5
        row["daylight_mae"] = float(mean_absolute_error(y_test[daylight], prediction[daylight])) if daylight.any() else float("nan")
        comparison_rows.append(row)
    baseline_row = {"model": "Persistence baseline", "cv_mae_mean": float(np.mean(baseline_scores)),
                    "cv_mae_std": float(np.std(baseline_scores)), **_metrics(y_test, baseline_pred)}
    daylight_test = test["dc_power_now"].to_numpy() >= 0.5
    baseline_row["daylight_mae"] = float(mean_absolute_error(y_test[daylight_test], baseline_pred[daylight_test])) if daylight_test.any() else float("nan")
    comparison_rows.append(baseline_row)
    comparison = pd.DataFrame(comparison_rows).sort_values("cv_mae_mean").reset_index(drop=True)

    # Unsupervised sensor-pattern scores are fitted on training daylight only.
    sensor_cols = [column for column in SENSOR_FEATURES if column in features]
    train_day = train.loc[train["dc_power_now"] >= 0.5, sensor_cols]
    test_sensor = test[sensor_cols]
    isolation = make_pipeline(
        SimpleImputer(strategy="median"), RobustScaler(),
        IsolationForest(n_estimators=180, contamination=0.01, random_state=42, n_jobs=-1),
    )
    daylight_test_mask = test["dc_power_now"].to_numpy() >= 0.5
    anomaly_predict = np.zeros(len(test), dtype=bool)
    anomaly_score = np.full(len(test), np.nan, dtype=float)
    if len(train_day) >= 50 and daylight_test_mask.any():
        isolation.fit(train_day)
        daylight_test_sensor = test_sensor.loc[daylight_test_mask]
        anomaly_predict[daylight_test_mask] = isolation.predict(daylight_test_sensor) == -1
        anomaly_score[daylight_test_mask] = -isolation.decision_function(daylight_test_sensor)

    residual = model_test_pred - y_test
    underperformance = (test["dc_power_now"].to_numpy() >= 0.5) & (residual > threshold)
    predictions = pd.DataFrame({
        "forecast_timestamp": test["forecast_timestamp"].to_numpy(),
        "actual_ac_power": y_test,
        "predicted_ac_power": model_test_pred,
        "persistence_prediction": baseline_pred,
        "underperformance_residual": residual,
        "dc_power": test["dc_power_now"].to_numpy(),
        "inverter_temperature": test["inverter_temp_now"].to_numpy(),
        "underperformance_alert": underperformance,
        "telemetry_anomaly": anomaly_predict,
        "telemetry_anomaly_score": anomaly_score,
    })
    daylight = predictions["dc_power"] >= 0.5
    selected_metrics = _metrics(y_test, model_test_pred)
    selected_metrics.update({
        "daylight_mae": float(mean_absolute_error(y_test[daylight], model_test_pred[daylight])) if daylight.any() else float("nan"),
        "test_rows": float(len(test)),
        "underperformance_alerts": float(predictions["underperformance_alert"].sum()),
        "telemetry_anomalies": float(predictions["telemetry_anomaly"].sum()),
    })

    return Experiment(
        comparison=comparison,
        predictions=predictions,
        selected_model=selected,
        model_name=model_name,
        features=features,
        threshold=threshold,
        calibration_rows=len(calibration),
        split_timestamps={
            "train_end": train["forecast_timestamp"].iloc[-1].isoformat(),
            "calibration_start": calibration["forecast_timestamp"].iloc[0].isoformat(),
            "calibration_end": calibration["forecast_timestamp"].iloc[-1].isoformat(),
            "test_start": test["forecast_timestamp"].iloc[0].isoformat(),
            "test_end": test["forecast_timestamp"].iloc[-1].isoformat(),
        },
        metrics=selected_metrics,
    )
