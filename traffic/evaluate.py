"""Evaluate saved weights and naive baselines on identical rolling forecast origins."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .data import DAY, HORIZONS, ROOT, STATIONS, TEST_END, TRAIN_END, VAL_END, TrafficData
from .networks import FlowForecaster
from .train import predict, write_json, write_rows

NAMES = ("persistence", "daily", "gru_plain", "gru_time", "lstm_time", "gru_robust")
SCENARIOS = {"clean": 0, "gap15": 3}


def metric_rows(model, scenario, truth, prediction, mask=None, **extra):
    """Aggregate raw-vehicle errors; pooled RMSE is sqrt(mean(all squared residuals))."""
    residual = prediction.astype(np.float64) - truth
    include = np.ones_like(truth, dtype=bool) if mask is None else np.broadcast_to(mask, truth.shape)
    rows = []
    for horizon in (0, 5, 10, 15):
        if horizon:
            col = horizon // 5 - 1
            values = residual[:, col][include[:, col]]
        else:
            values = residual[include]
        rows.append(dict(model=model, scenario=scenario, horizon_min=horizon, n=int(values.size),
                         mae=float(np.abs(values).mean()), rmse=float(np.sqrt(np.square(values).mean())),
                         **extra))
    return rows


def get_periods(origins):
    hour = ((origins[:, None] + np.arange(1, HORIZONS + 1)) % DAY) // 12
    morning = (hour >= 7) & (hour < 9)
    evening = (hour >= 17) & (hour < 19)
    return {"morning": morning, "evening": evening, "offpeak": ~(morning | evening)}


def load_network(model_path):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    network = FlowForecaster(cfg["architecture"], 6 if cfg["calendar"] else 2, cfg["hidden"])
    network.load_state_dict(checkpoint["state_dict"])
    return network.eval(), cfg["calendar"]


def forecast(name, data, origins, sensors, gap, network=None):
    if name == "persistence":
        return np.repeat(data.flow[origins - gap, sensors, None], HORIZONS, axis=1)
    if name == "daily":
        steps = origins[:, None] + np.arange(1, HORIZONS + 1) - DAY
        return data.flow[steps, sensors[:, None]]
    model, calendar = network
    return predict(model, data, origins, sensors, calendar, gap)


def evaluate(data, output):
    models, results = output / "models", output / "results"
    results.mkdir(parents=True, exist_ok=True)
    t, s = data.examples(VAL_END, TEST_END)
    truth = data.targets(t, s)
    n_time = len(t) // len(STATIONS)
    shape = (n_time, len(STATIONS), HORIZONS)
    archive = {"origin": np.unique(t), "station_indices": STATIONS, "truth": truth.reshape(shape)}
    overall, periods, stations = [], [], []
    period_masks = get_periods(t)
    fixtures = []
    # Vary time of day and station, including first and last valid evaluation case.
    probes = [0, 16 * 146 + 6, 16 * (5 * DAY + 215) + 11, len(t) - 1]
    for name in NAMES:
        network = load_network(models / f"{name}.pt") if name not in ("daily", "persistence") else None
        for scenario, gap in SCENARIOS.items():
            prediction = forecast(name, data, t, s, gap, network)
            if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid forecasts from {name} on {scenario}")
            archive[f"{name}_{scenario}"] = prediction.reshape(shape)
            overall.extend(metric_rows(name, scenario, truth, prediction))
            for period, mask in period_masks.items():
                periods.extend(metric_rows(name, scenario, truth, prediction, mask, period=period))
            for column, station_id in enumerate(STATIONS):
                stations.extend(metric_rows(name, scenario, truth, prediction, (s == column)[:, None],
                                            station=int(station_id)))
            for row in probes:
                fixtures.append(dict(model=name, scenario=scenario, gap=gap, origin=int(t[row]),
                                     station=int(STATIONS[s[row]]), station_pos=int(s[row]),
                                     prediction=prediction[row].tolist(), truth=truth[row].tolist()))
    write_rows(results / "metrics.csv", overall)
    write_rows(results / "periods.csv", periods)
    write_rows(results / "stations.csv", stations)
    write_json(results / "demo_fixtures.json", fixtures)
    np.savez_compressed(results / "test_predictions.npz", **archive)
    for row in overall:
        if row["horizon_min"] == 0:
            print(f"{row['model']:12s} {row['scenario']:6s} MAE={row['mae']:.3f}  RMSE={row['rmse']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pems08.npz")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=3)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    evaluate(TrafficData(options.data), options.output)


if __name__ == "__main__":
    main()
