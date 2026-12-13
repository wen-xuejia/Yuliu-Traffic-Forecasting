"""Independently check the source, chronology, missing-input isolation, weights and errors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import HORIZONS, ROOT, STATIONS, TEST_END, TRAIN_END, VAL_END, TrafficData
from .evaluate import NAMES, SCENARIOS, forecast, load_network


def verify(root, data_path):
    results = root / "results"
    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != metadata["data_sha256"]:
        raise ValueError("Source hash mismatch")
    with np.load(data_path, allow_pickle=False) as source:
        raw = source["data"][:, STATIONS, 0]
    data = TrafficData(data_path)
    np.testing.assert_allclose(data.mean, raw[:TRAIN_END].mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(data.std, raw[:TRAIN_END].std(axis=0), rtol=1e-6)

    previous_last = -1
    for lo, hi in ((0, TRAIN_END), (TRAIN_END, VAL_END), (VAL_END, TEST_END)):
        t, s = data.examples(lo, hi)
        if t.min() + 1 <= previous_last or t.min() + 1 < lo or t.max() + HORIZONS != hi - 1:
            raise ValueError("Targets cross split boundaries")
        np.testing.assert_array_equal(np.unique(t), np.arange(max(11, lo - 1), hi - 3))
        previous_last = int(t.max() + HORIZONS)
    rng = np.random.default_rng(170)
    probes = np.sort(rng.choice(len(t), 13, replace=False))
    probe_t, probe_s = t[probes], s[probes]
    t0, s0 = probe_t[:1], probe_s[:1]
    original_targets = data.targets(t0, s0).copy()
    original_inputs = data.inputs(t0, s0, gaps=3).copy()
    # Change the tail in underlying arrays, then change future observations as a separate check.
    for steps in (slice(t0[0] - 2, t0[0] + 1), slice(t0[0] + 1, t0[0] + 4)):
        source_values = data.flow[steps, s0[0]].copy()
        source_norm = data.norm[steps, s0[0]].copy()
        data.flow[steps, s0[0]] += 999
        data.norm[steps, s0[0]] += 7
        np.testing.assert_array_equal(data.inputs(t0, s0, gaps=3), original_inputs)
        if steps.start <= t0[0]:
            np.testing.assert_array_equal(data.targets(t0, s0), original_targets)
        data.flow[steps, s0[0]] = source_values
        data.norm[steps, s0[0]] = source_norm
    np.testing.assert_array_equal(original_inputs[0, :, 1], np.r_[np.ones(9), np.zeros(3)])
    np.testing.assert_array_equal(original_inputs[0, -3:, 0], np.repeat(original_inputs[0, -4, 0], 3))

    with (results / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        reported = {(row["model"], row["scenario"], int(row["horizon_min"])): row
                    for row in csv.DictReader(stream)}
    with np.load(results / "test_predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["origin"], np.unique(t))
        np.testing.assert_array_equal(archive["station_indices"], STATIONS)
        truth = archive["truth"].reshape(-1, 3)
        raw_truth = raw[t[:, None] + np.arange(1, 4), s[:, None]]
        np.testing.assert_array_equal(truth, raw_truth)
        count = 0
        for name in NAMES:
            network = None
            if name not in ("daily", "persistence"):
                network = load_network(root / "models" / f"{name}.pt")
                with np.load(root / "models" / f"{name}.npz", allow_pickle=False) as weights:
                    for key, tensor in network[0].state_dict().items():
                        np.testing.assert_array_equal(weights[key], tensor.numpy())
            for scenario, gap in SCENARIOS.items():
                prediction = archive[f"{name}_{scenario}"].reshape(-1, 3)
                replay = forecast(name, data, probe_t, probe_s, gap, network)
                np.testing.assert_allclose(replay, prediction[probes], rtol=2e-6, atol=2e-4)
                for horizon in (0, 5, 10, 15):
                    err = prediction.astype(np.float64) - raw_truth
                    if horizon:
                        err = err[:, horizon // 5 - 1]
                    row = reported[name, scenario, horizon]
                    if int(row["n"]) != err.size:
                        raise ValueError("Metric sample count mismatch")
                    np.testing.assert_allclose([float(row["mae"]), float(row["rmse"])],
                                               [np.abs(err).mean(), np.sqrt(np.mean(err ** 2))],
                                               rtol=1e-10)
                    count += 1
    print(f"PASS | source integrity, target chronology, train-only scaling and masked-input isolation")
    print(f"PASS | {count} MAE/RMSE pairs, {len(probes) * len(NAMES) * len(SCENARIOS)} forecast replays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pems08.npz")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.root, args.data)


if __name__ == "__main__":
    main()
