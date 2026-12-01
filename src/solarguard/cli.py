"""Command-line entry point for the SolarGuard experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from solarguard.data import DEFAULT_DATA_PATH, load_data
from solarguard.modeling import run_experiment
from solarguard.visualization import save_preview


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SolarGuard AI on the bundled PVDAQ sample.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Combined PVDAQ CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory (gitignored)")
    args = parser.parse_args()

    data = load_data(args.data)
    experiment = run_experiment(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiment.comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    experiment.predictions.to_csv(args.output_dir / "holdout_predictions_and_alerts.csv", index=False)
    summary = {
        "selected_model": experiment.model_name,
        "metrics": experiment.metrics,
        "underperformance_threshold_source_units": experiment.threshold,
        "features": experiment.features,
        "chronological_splits": experiment.split_timestamps,
    }
    (args.output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(experiment.selected_model, args.output_dir / "forecast_model.joblib")
    save_preview(experiment, args.output_dir / "solarguard_preview.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
