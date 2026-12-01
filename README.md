# SolarGuard AI

**Short-horizon solar power forecasting and explainable performance-anomaly review.**

SolarGuard AI trains and evaluates forecasting models on real public PV inverter telemetry. It predicts the next recorded AC-power sample and surfaces two separate review signals: calibrated underperformance residuals and unusual multivariate telemetry patterns. It is designed as a reproducible portfolio project, not a production alarm system or fault classifier.

> [!NOTE]
> Results below are generated from NREL PVDAQ system 14511. The included sample has inverter telemetry but no irradiance or weather channel, so alerts are not weather-normalized and do not identify faults.

## What it does

- Cleans the PVDAQ sample and treats `-1000000` sensor values as invalid sentinels.
- Builds a next-sample forecast dataset using only present and past inverter readings, lags, and calendar cycles.
- Compares a histogram gradient-boosting model and Extra Trees with a persistence baseline.
- Uses expanding-window validation, then a strictly later calibration block and untouched chronological holdout.
- Calibrates daylight underperformance flags from positive forecast residuals and separately fits an Isolation Forest to sensor combinations.
- Provides a Streamlit dashboard, command-line reports, an automated test suite, and CI.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/engwjdan/SolarGuard-AI.git
cd SolarGuard-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the evaluation from the command line:

```bash
solarguard --output-dir outputs
```

This writes the model comparison, held-out forecasts and flags, metrics JSON, fitted forecasting model, and a preview chart under `outputs/` (ignored by Git). Rebuild the combined source CSV from the documented OEDI objects with:

```bash
python scripts/download_data.py
```

Run tests with `python -m pip install -e ".[dev]"` followed by `pytest -q`.

## Data and attribution

The repository includes corrected PVDAQ CSV files for system **14511**, public site identifier `PVDB_0022F20139C6`. The system metadata lists a 16.08 kW DC nameplate and the `America/Los_Angeles` time zone. The selected corrected files combine to 17,293 records before quality filtering. Timestamps are preserved as naive local times as published; this project does not infer daylight-saving folds or UTC offsets. Power values remain in the source's published units with no undocumented conversion.

The upstream record is [Photovoltaic Data Acquisition (PVDAQ) Public Datasets](https://data.openei.org/submissions/4568), DOI [10.25984/1846021](https://doi.org/10.25984/1846021), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite as: Deline, C., Perry, K., Deceglie, M., Muller, M., Sekulic, W., & Jordan, D. (2021). *Photovoltaic Data Acquisition (PVDAQ) Public Datasets*. NREL / Open Energy Data Initiative. See [`data/README.md`](data/README.md) for field handling, direct file sources, and limitations.

## Method and validation

The target is the next recorded AC-power reading, restricted to intervals between 10 and 20 minutes (typically 15 minutes). The feature set uses only telemetry available at the forecast origin, its recent lags, and time-of-day and annual cycles. Samples are ordered by timestamp and split 60% / 20% / 20% into training, calibration, and final test blocks. Three-fold expanding-window validation runs inside the training block only. The model choice never sees calibration or test labels.

The underperformance threshold is the 99th percentile of positive daylight residuals in the calibration block, with a small minimum floor. A flag means measured AC power was below forecast by more than this calibrated threshold while DC power was present. Isolation Forest identifies unusual telemetry combinations separately. Neither method has labeled fault examples, so this repository reports descriptive flags rather than precision/recall or diagnosis claims.

### Holdout results

Measured on the final 20% chronological holdout (3,042 next-sample forecasts). Values are in PVDAQ source units; they are not converted or weather-normalized.

| Model | CV MAE | Holdout MAE | Daylight MAE | Holdout RMSE | Holdout R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extra Trees (selected) | 0.4333 | 0.3345 | 0.3886 | 0.6833 | 0.9116 |
| Persistence baseline | 0.4635 | 0.4626 | 0.5334 | 0.8397 | 0.8666 |
| Histogram gradient boosting | 0.4803 | 0.3547 | 0.4082 | 0.6844 | 0.9114 |

Model selection used the lowest mean expanding-window CV MAE inside the training period. On this particular holdout, Extra Trees improved MAE over persistence by about 27.7%. The underperformance detector produced 21 review flags and the separate Isolation Forest marked 67 daytime telemetry records as unusual. These counts are not validated fault labels. Reproduce them with `solarguard --output-dir outputs`; see the JSON and CSV outputs for the exact splits and values.

![SolarGuard forecast and anomaly review on the chronological holdout](assets/solarguard_preview.png)

## Project layout

```text
app.py                         Streamlit dashboard
src/solarguard/data.py         Source-aware data cleaning
src/solarguard/modeling.py     Time-aware model training and alert calibration
src/solarguard/visualization.py Reproducible holdout chart
scripts/download_data.py      Rebuild the bundled data sample
 data/raw/                     Corrected source CSV files
 data/processed/               Combined PVDAQ sample
tests/                         Data, leakage, and end-to-end tests
```


## Code license

The included upstream PVDAQ data is attributed and redistributed under CC BY 4.0 as described above. No separate reuse license has been selected for the project source code.

## Responsible-use notes

The flags are prompts for human review, not maintenance instructions. Cloud transients, curtailment, clipping, missing readings, meter issues, sensor drift, and equipment changes can all affect residuals. Validate against irradiance, weather, operational context, and site-specific engineering limits before operational use. No information in this repository establishes a fault, lost energy, or guaranteed forecast performance.

## Author

**Wijdan Saad** · Smart Systems & Computer Engineering

From Gaza to the World · Building Intelligence. Creating Impact.
