"""Reproducible Matplotlib views for the portfolio README and CLI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from solarguard.modeling import Experiment

NAVY = "#17324D"
BLUE = "#3C8DAD"
GOLD = "#F2B134"
RED = "#D95D5D"
MUTED = "#617487"


def save_preview(experiment: Experiment, destination: str | Path) -> Path:
    """Save a compact two-panel holdout forecast/residual visual."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = experiment.predictions.copy()
    frame["forecast_timestamp"] = __import__("pandas").to_datetime(frame["forecast_timestamp"])
    daylight = frame[frame["dc_power"] >= 0.5].copy()
    chart = daylight.iloc[: 7 * 24 * 4] if len(daylight) else frame.iloc[: 7 * 24 * 4]
    alert = chart[chart["underperformance_alert"]]

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(12.6, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]}
    )
    fig.patch.set_facecolor("#F5F8FA")
    for ax in (ax_top, ax_bottom):
        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#D8E0E7")

    ax_top.plot(chart["forecast_timestamp"], chart["actual_ac_power"], color=NAVY,
                linewidth=1.6, label="Observed AC power")
    ax_top.plot(chart["forecast_timestamp"], chart["predicted_ac_power"], color=BLUE,
                linewidth=1.3, alpha=0.95, label=f"{experiment.model_name} forecast")
    if not alert.empty:
        ax_top.scatter(alert["forecast_timestamp"], alert["actual_ac_power"], color=RED,
                       s=35, zorder=5, label="Underperformance review flag")
    ax_top.set_title("SolarGuard AI | PVDAQ system 14511", loc="left", color=NAVY, fontsize=15, pad=14)
    ax_top.set_ylabel("AC power · source units", color=MUTED)
    ax_top.legend(frameon=False, ncol=3, loc="upper right")

    residual = chart["underperformance_residual"]
    ax_bottom.axhline(0, color="#8A9AA8", linewidth=0.9)
    ax_bottom.axhline(experiment.threshold, color=GOLD, linestyle="--", linewidth=1.5,
                      label="Calibrated underperformance threshold")
    ax_bottom.plot(chart["forecast_timestamp"], residual, color=BLUE, linewidth=1.0, alpha=0.8,
                   label="Forecast − observed")
    if not alert.empty:
        ax_bottom.scatter(alert["forecast_timestamp"], alert["underperformance_residual"],
                          color=RED, s=28, zorder=5)
    ax_bottom.set_ylabel("Residual · source units", color=MUTED)
    ax_bottom.set_xlabel("Local timestamp as published by PVDAQ", color=MUTED)
    ax_bottom.legend(frameon=False, loc="upper right")
    ax_bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_bottom.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    fig.autofmt_xdate(rotation=0)
    fig.text(0.99, 0.012, "Chronological holdout · alerts are review cues, not fault diagnoses",
             ha="right", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0.02, 0.04, 0.99, 0.98), h_pad=1.2)
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return destination
