"""Compare NazarDoori AI interpolated distances with tape measurements.

Usage:
    python scripts/evaluate.py [path/to/measurements.csv] [--out results.csv]

CSV columns:
    clip                 clip name
    t_det_s              time (s) of the first reliable detection in the app
    tape_distance_m      distance (m) measured on the ground with a tape
    marker_times_s       marker times in seconds, separated by ';'
    marker_distances_m   marker distances in metres, separated by ';'

The bundled data/demo_tape_measurements.csv is DEMO DATA. It is made up to
test this script. It is not a real field measurement. Replace it with your
own rows to evaluate real clips.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nazardoori.distance import interpolate_distance, prepare_markers  # noqa: E402

REQUIRED_COLUMNS = {"clip", "t_det_s", "tape_distance_m", "marker_times_s", "marker_distances_m"}


def parse_list(text) -> list:
    return [float(part) for part in str(text).replace(",", ";").split(";") if part.strip() != ""]


def evaluate(csv_path: str):
    """Return (per-clip DataFrame, summary dict)."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")
    if len(df) == 0:
        raise ValueError(f"No rows in {csv_path}")

    rows = []
    for _, row in df.iterrows():
        times, dists = prepare_markers(parse_list(row["marker_times_s"]), parse_list(row["marker_distances_m"]))
        t_det = float(row["t_det_s"])
        app_distance, in_range = interpolate_distance(times, dists, t_det, assume_sorted=True)
        tape = float(row["tape_distance_m"])
        error = app_distance - tape
        rows.append(
            {
                "clip": str(row["clip"]),
                "t_det_s": t_det,
                "tape_distance_m": tape,
                "app_distance_m": round(app_distance, 2),
                "error_m": round(error, 2),
                "abs_error_m": round(abs(error), 2),
                "in_marker_range": in_range,
            }
        )
    out = pd.DataFrame(rows)
    summary = {
        "n": int(len(out)),
        "mae_m": float(out["abs_error_m"].mean()),
        "bias_m": float(out["error_m"].mean()),
        "rmse_m": float((out["error_m"] ** 2).mean() ** 0.5),
        "max_abs_error_m": float(out["abs_error_m"].max()),
    }
    return out, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare app distances with tape measurements.")
    parser.add_argument("csv", nargs="?", default=str(ROOT / "data" / "demo_tape_measurements.csv"))
    parser.add_argument("--out", default=None, help="Optional path to save the per-clip table as CSV.")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    out, summary = evaluate(str(csv_path))
    print("NazarDoori AI - distance evaluation (app interpolation vs tape measurement)")
    if "demo" in csv_path.name.lower():
        print("NOTE: DEMO DATA. These rows are made up to test the script. They are not real measurements.")
    print()
    print(out.to_string(index=False))
    print()
    print(
        f"clips: {summary['n']} | MAE: {summary['mae_m']:.2f} m | bias: {summary['bias_m']:+.2f} m | "
        f"RMSE: {summary['rmse_m']:.2f} m | max abs error: {summary['max_abs_error_m']:.2f} m"
    )
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Saved table to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
