"""PVDAQ loading and quality handling; raw sentinel values are never imputed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "pvdaq_14511.csv"

COLUMN_MAP = {
    "temperature_inverter_inv_30192": "inverter_temp",
    "ac_energy_cumulative_inv_30192": "ac_energy_cumulative",
    "dc_voltage_inv_30192": "dc_voltage",
    "dc_power_inv_30192": "dc_power",
    "dc_current_inv_30192": "dc_current",
    "ac_voltage_inv_30192": "ac_voltage",
    "ac_power_inv_30192": "ac_power",
    "ac_current_inv_30192": "ac_current",
    "ac_energy_other_inv_30192": "ac_energy_other",
    "ac_frequency_inv_30192": "frequency",
}
NUMERIC_COLUMNS = ["inverter_temp", *COLUMN_MAP.values()]
REQUIRED_COLUMNS = ("ac_power", "dc_power")


def clean_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize PVDAQ field names and drop rows that cannot support forecasting."""
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    if "measured_on" in data and "timestamp" not in data:
        data = data.rename(columns={"measured_on": "timestamp"})
    data = data.rename(columns=COLUMN_MAP)
    if "timestamp" not in data:
        raise ValueError("PVDAQ input must include a timestamp or measured_on column")

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    numeric_columns = [column for column in NUMERIC_COLUMNS if column in data.columns]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data.loc[data[column].abs() >= 999_999, column] = np.nan

    missing_required = [column for column in REQUIRED_COLUMNS if column not in data]
    if missing_required:
        raise ValueError(f"Required PVDAQ channels are missing: {missing_required}")
    data = data.dropna(subset=["timestamp", *REQUIRED_COLUMNS])
    data = data[(data["ac_power"] >= 0) & (data["dc_power"] >= 0)]
    data = (
        data.sort_values("timestamp", kind="stable")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)
    )
    return data


def load_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the checked-in combined sample and apply source-aware cleaning."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    return clean_dataframe(pd.read_csv(path))


def quality_report(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict[str, object]:
    """Return a small reproducible data-quality summary for reports and the UI."""
    intervals = cleaned["timestamp"].diff().dropna().dt.total_seconds().div(60)
    return {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(cleaned)),
        "removed_rows": int(len(raw) - len(cleaned)),
        "start": cleaned["timestamp"].min().isoformat(),
        "end": cleaned["timestamp"].max().isoformat(),
        "median_interval_minutes": float(intervals.median()) if len(intervals) else None,
        "sentinel_values_replaced": int(
            sum((pd.to_numeric(raw.get(key), errors="coerce").abs() >= 999_999).sum()
                for key in COLUMN_MAP if key in raw)
        ),
    }
