"""Download and combine the small corrected PVDAQ system 14511 sample."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_PATH = ROOT / "data" / "processed" / "pvdaq_14511.csv"
BASE_URL = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/pvdata/system_id=14511/"
FILES = (
    "year=2014/14511_ac_20140101_20141231_corrected.csv",
    "year=2015/14511_ac_20150101_20151014_corrected.csv",
    "year=2016/14511_ac_20160114_20160220_corrected.csv",
)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "SolarGuardAI/1.0 (educational PVDAQ data reproduction)"
    frames: list[pd.DataFrame] = []

    for relative_path in FILES:
        filename = Path(relative_path).name
        target = RAW_DIR / filename
        if not target.exists():
            response = session.get(BASE_URL + relative_path, timeout=60)
            response.raise_for_status()
            if b"measured_on" not in response.content[:512]:
                raise ValueError(f"Unexpected response while downloading {filename}")
            target.write_bytes(response.content)
        frame = pd.read_csv(target)
        if "measured_on" not in frame.columns or "ac_power_inv_30192" not in frame.columns:
            raise ValueError(f"Unexpected PVDAQ schema in {target}")
        frames.append(frame)
        print(f"Loaded {len(frame):,} rows from {filename}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.rename(columns={"measured_on": "timestamp"})
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
    combined = (
        combined.dropna(subset=["timestamp"])
        .sort_values("timestamp", kind="stable")
        .drop_duplicates(subset="timestamp", keep="last")
        .reset_index(drop=True)
    )
    combined.to_csv(OUTPUT_PATH, index=False, float_format="%.8g")
    print(f"Wrote {len(combined):,} records to {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
