# Reproducible evaluation snapshot

These files are generated from the bundled PVDAQ system 14511 sample by the current code version. Run `solarguard --output-dir outputs` to rebuild the full reports locally. The model comparison and evaluation summary are checked in so that the portfolio result can be inspected without launching the dashboard.

- `evaluation.json`: selected model, holdout metrics, calibration threshold, feature names, and chronological split boundaries.
- `model_comparison.csv`: expanding-window CV and chronological holdout metrics for Extra Trees, histogram gradient boosting, and persistence.
- `holdout_predictions.csv`: final test-block observations, predictions, review flags, and telemetry-anomaly scores.

Metrics are in the original PVDAQ channel units. Alerts are unsupervised review cues and are not labeled fault diagnoses.
