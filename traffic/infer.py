"""Predict one replay origin from the dataset and a saved checkpoint."""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from .data import DAY, HISTORY, HORIZONS, ROOT, STATIONS, TEST_END, TrafficData
from .evaluate import NAMES, forecast, load_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", type=int, choices=STATIONS.tolist(), required=True,
                        help="Zero-based original array column")
    parser.add_argument("--origin", required=True, help="Local time of the last history slot (YYYY-MM-DDTHH:MM)")
    parser.add_argument("--model", choices=NAMES, default="gru_robust")
    parser.add_argument("--missing", type=int, choices=range(7), default=0, help="Hidden trailing five-minute slots")
    parser.add_argument("--data", type=Path, default=ROOT / "data/pems08.npz")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    try:
        origin = datetime.fromisoformat(args.origin)
    except ValueError:
        parser.error("--origin must be an ISO local time")
    if origin.tzinfo is not None:
        parser.error("Use a local timestamp without UTC offset")
    seconds = (origin - datetime(2016, 7, 1)).total_seconds()
    if seconds % 300:
        parser.error("The origin must align to the five-minute grid")
    t = int(seconds // 300)
    first_origin = DAY - 1 if args.model == "daily" else HISTORY - 1
    if not first_origin <= t < TEST_END - HORIZONS:
        parser.error("The origin must have enough historical context and three recorded targets")
    data = TrafficData(args.data)
    sensor = int(np.flatnonzero(STATIONS == args.station)[0])
    torch.set_num_threads(1)
    network = None if args.model in ("persistence", "daily") else load_network(args.models / f"{args.model}.pt")
    times, sensors = np.array([t]), np.array([sensor])
    predicted = forecast(args.model, data, times, sensors, args.missing, network)[0]
    actual = data.targets(times, sensors)[0]
    print(json.dumps({"station_index": args.station, "model": args.model, "origin": origin.isoformat(),
                      "hidden_history_steps": args.missing, "unit": "vehicles/5 min",
                      "forecasts": [{"time": (origin + timedelta(minutes=5 * (i + 1))).isoformat(),
                                     "predicted": round(float(predicted[i]), 3), "observed": float(actual[i])}
                                    for i in range(HORIZONS)]}, indent=2))


if __name__ == "__main__":
    main()
