"""Measure peak timing and the signed MW gap at both peak hours, without training.

From a PeakTK checkout, run
    PYTHONPATH=. python tests/example_peak_hour_validation.py
or pass a CSV with columns area,day,he,demand_mw,forecast_mw. Each local day
must have hours ending 1..24 and a unique maximum in each series. This example
excludes clock-change days and ties rather than imposing a tie policy on PeakTK.
"""
import argparse

import numpy as np
import pandas as pd

from peaktk.metrics.metrics import peak_hour_accuracy
from peaktk.stats.peakday_helper import find_peak_hour_gt


def compare(frame):
    """Return one row per area-day and PeakTK's top-one metrics."""
    if frame.empty or frame[["area", "day"]].isna().any().any():
        raise ValueError("Supply at least one labeled area-day")
    days = []
    values = []
    for key, group in frame.groupby(["area", "day"], sort=True):
        group = group.sort_values("he")
        if group.he.tolist() != list(range(1, 25)):
            raise ValueError(f"{key} needs hours ending 1 through 24 exactly once")
        pair = group[["demand_mw", "forecast_mw"]].to_numpy(dtype=float)
        if not np.isfinite(pair).all():
            raise ValueError(f"{key} has missing or non-finite MW values")
        if ((pair == pair.max(axis=0)).sum(axis=0) != 1).any():
            raise ValueError(f"{key} has a tied peak")
        days.append(key)
        values.append(pair)

    data = np.stack(values)
    actual = find_peak_hour_gt(data[:, :, 0], 1)
    forecast = find_peak_hour_gt(data[:, :, 1], 1)
    rows = []
    for (area, day), pair, observed, predicted in zip(days, data, actual, forecast):
        # PeakTK uses zero-based positions. Report local hour-ending labels.
        i, j = int(observed.argmax()), int(predicted.argmax())
        gap = pair[:, 0] - pair[:, 1]
        rows.append({
            "area": area, "day": day,
            "demand_he": i + 1, "demand_gap_mw": gap[i],
            "forecast_he": j + 1, "forecast_gap_mw": gap[j],
            "same_hour": i == j, "opposite_signs": gap[i] * gap[j] < 0,
        })
    return pd.DataFrame(rows), peak_hour_accuracy(actual, forecast)


def example():
    """Synthetic day with the forecast peak one hour early."""
    sample = pd.DataFrame({
        "area": "demo", "day": "2025-01-15", "he": range(1, 25),
        "demand_mw": 100, "forecast_mw": 100,
    })
    sample.loc[sample.he == 17, ["demand_mw", "forecast_mw"]] = [110, 125]
    sample.loc[sample.he == 18, ["demand_mw", "forecast_mw"]] = [130, 120]
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="local file of paired hourly MW")
    args = parser.parse_args()
    result, scores = compare(pd.read_csv(args.csv) if args.csv else example())
    print(result.to_string(index=False))
    print("Recall %.6f, precision %.6f, balanced accuracy %.6f" % scores)
