"""Build the offline process-page data from the original file, fitted models and experiment logs."""
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# Support both python demo/build_process.py and python -m demo.build_process.
PROJECT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT))

from experiments.ridge import errors, predict as ridge_predict
from traffic.data import DAY, HORIZONS, STATIONS, TEST_END, TRAIN_END, VAL_END, TrafficData
from traffic.networks import FlowForecaster

RESULTS = PROJECT / "results"
SPLITS = [("train", 0, TRAIN_END), ("validation", TRAIN_END, VAL_END), ("test", VAL_END, TEST_END)]
EXAMPLE_ORIGIN = 55 * DAY + 98  # 2016-08-25 08:10


def read_rows(filename):
    """Preserve identifiers and dates and expose numeric/boolean CSV fields as native JSON types."""
    def typed(value):
        if value in ("True", "False"):
            return value == "True"
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value

    with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as stream:
        return [{key: typed(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def data_summary(data, raw, metadata):
    start = datetime.fromisoformat(metadata["start"])
    days = np.arange(TRAIN_END // DAY)
    weekday = ((start.weekday() + days) % 7) < 5
    train_days = data.flow[:TRAIN_END].reshape(-1, DAY, len(STATIONS))
    weekday_profile = train_days[weekday].mean(axis=0, dtype=np.float64)
    weekend_profile = train_days[~weekday].mean(axis=0, dtype=np.float64)
    quality = {
        "shape": list(raw.shape), "selectedStations": STATIONS.tolist(),
        "selectedCells": int(data.flow.size), "finiteCount": int(np.isfinite(data.flow).sum()),
        "zeroCount": int((data.flow == 0).sum()), "weekdayDays": int(weekday.sum()),
        "weekendDays": int((~weekday).sum()), "frequencyMinutes": metadata["frequency_minutes"],
        "rawStart": metadata["start"], "sampleColumns": ["step", "flow", "occupancy", "speed"],
        "exampleOrigin": EXAMPLE_ORIGIN,
    }
    periods = []
    for key, lo, hi in SPLITS:
        origins, _ = data.examples(lo, hi)
        periods.append({
            "id": key, "lo": lo, "hi": hi, "days": (hi - lo) // DAY, "steps": hi - lo,
            "firstDate": (start + timedelta(minutes=5 * lo)).date().isoformat(),
            "lastDate": (start + timedelta(minutes=5 * (hi - 1))).date().isoformat(),
            "origins": len(origins) // len(STATIONS), "windows": len(origins),
            "targets": len(origins) * HORIZONS,
        })
    examples = range(3 * DAY + 8 * 12, 3 * DAY + 8 * 12 + 6)
    profiles = {}
    for col, station in enumerate(STATIONS):
        values = data.flow[:, col]
        by_split = {}
        for key, lo, hi in SPLITS:
            part = values[lo:hi]
            by_split[key] = {"steps": int(len(part)), "finiteCount": int(np.isfinite(part).sum()),
                             "zeroCount": int((part == 0).sum())}
        profiles[int(station)] = {
            "weekday": weekday_profile[:, col].tolist(), "weekend": weekend_profile[:, col].tolist(),
            "trainMean": float(data.mean[col]), "trainStd": float(data.std[col]),
            "zeroCount": int((values == 0).sum()), "finiteCount": int(np.isfinite(values).sum()),
            "min": float(values.min()), "max": float(values.max()), "splits": by_split,
            "samples": [[step, *raw[step, station, :].tolist()] for step in examples],
            "windowSample": [[step, *raw[step, station, :].tolist()]
                             for step in range(EXAMPLE_ORIGIN - 11, EXAMPLE_ORIGIN + HORIZONS + 1)],
        }
    return quality, periods, profiles


def add_ridge(data, overall, periods, stations):
    """Replay the saved linear model to obtain groups absent from the original Ridge CSV."""
    t, s = data.examples(VAL_END, TEST_END)
    y = data.targets(t, s)
    target_hours = (t[:, None] + np.arange(1, HORIZONS + 1)) % DAY // 12
    morning = (target_hours >= 7) & (target_hours < 9)
    evening = (target_hours >= 17) & (target_hours < 19)
    period_masks = {"morning": morning, "evening": evening, "offpeak": ~(morning | evening)}
    with np.load(PROJECT / "models/ridge.npz", allow_pickle=False) as file:
        weights = file["weights"]
    ridge_records = read_rows("ridge_metrics.csv")
    for scenario, gap in (("clean", 0), ("gap15", 3)):
        predicted = ridge_predict(data, t, s, weights, gap)
        base = {"model": "ridge", "scenario": scenario}
        for row in ridge_records:
            if row["missing_steps"] != gap:
                continue
            horizon = row["horizon_minutes"]
            cols = slice(None) if horizon == 0 else horizon // 5 - 1
            mae, rmse = errors(y[:, cols], predicted[:, cols])
            np.testing.assert_allclose([mae, rmse], [row["mae"], row["rmse"]], rtol=1e-6)
            overall.append(dict(**base, horizon_min=horizon, n=y[:, cols].size, mae=mae, rmse=rmse))
        for name, membership in period_masks.items():
            mae, rmse = errors(y[membership], predicted[membership])
            periods.append(dict(**base, period=name, horizon_min=0, n=int(membership.sum()),
                                mae=mae, rmse=rmse))
        for col, station in enumerate(STATIONS):
            membership = s == col
            mae, rmse = errors(y[membership], predicted[membership])
            stations.append(dict(**base, station=int(station), horizon_min=0, n=y[membership].size,
                                 mae=mae, rmse=rmse))


def validate_groups(overall, groups, expected_count):
    """The union of either the periods or stations must reproduce every pooled metric."""
    for row in overall:
        if row["horizon_min"]:
            continue
        parts = [part for part in groups if (part["model"], part["scenario"]) == (row["model"], row["scenario"])]
        counts = np.array([part["n"] for part in parts])
        if len(parts) != expected_count or counts.sum() != row["n"]:
            raise ValueError(f"Group counts differ for {row['model']}/{row['scenario']}")
        mae = np.average([part["mae"] for part in parts], weights=counts)
        rmse = np.sqrt(np.average([part["rmse"] ** 2 for part in parts], weights=counts))
        np.testing.assert_allclose([mae, rmse], [row["mae"], row["rmse"]], rtol=1e-8)


def main():
    metadata = json.loads((RESULTS / "metadata.json").read_text(encoding="utf-8"))
    data_path = PROJECT / "data/pems08.npz"
    data = TrafficData(data_path)
    with np.load(data_path, allow_pickle=False) as source:
        quality, splits, profiles = data_summary(data, source["data"], metadata)
    overall = read_rows("metrics.csv")
    periods = [r for r in read_rows("periods.csv") if r["horizon_min"] == 0]
    stations = [r for r in read_rows("stations.csv") if r["horizon_min"] == 0]
    add_ridge(data, overall, periods, stations)
    validate_groups(overall, periods, 3)
    validate_groups(overall, stations, len(STATIONS))
    tuning = read_rows("tuning.csv")
    model_shapes = {}
    for config in [*tuning, *metadata["model_configs"].values()]:
        key = f"{config['model']}:{config['hidden']}"
        if key in model_shapes:
            continue
        features = 6 if config["calendar"] else 2
        model = FlowForecaster(config["architecture"], features, config["hidden"])
        model_shapes[key] = {
            "architecture": config["architecture"].upper(), "inputFeatures": features,
            "hidden": model.rnn.hidden_size, "layers": model.rnn.num_layers,
            "output": model.head.out_features,
            "recurrentParameters": sum(p.numel() for p in model.rnn.parameters()),
            "headParameters": sum(p.numel() for p in model.head.parameters()),
        }
    payload = {
        "quality": quality, "splits": splits, "profiles": profiles,
        "params": metadata, "history": read_rows("history.csv"), "tuning": tuning,
        "modelShapes": model_shapes,
        "ridgeTuning": read_rows("ridge_tuning.csv"),
        "overall": overall, "periods": periods, "stations": stations,
        "daily": read_rows("daily_gap_comparison.csv"),
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    dest = PROJECT / "demo/process-results.js"
    temp = dest.with_suffix(".tmp")
    temp.write_text(f"window.PROCESS_RESULTS={encoded};\n", encoding="utf-8")
    temp.replace(dest)
    print(f"Exported {len(splits)} splits, {len(profiles)} station profiles, {len(overall)} metrics, "
          f"{len(periods)} period rows and {len(stations)} station rows to {dest.name}.")


if __name__ == "__main__":
    main()
