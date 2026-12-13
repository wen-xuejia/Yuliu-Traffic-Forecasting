"""Train a direct multi-output ridge regression on exactly the sequence model splits.

Run from the project root: python -m experiments.ridge
"""
import csv
from pathlib import Path

import numpy as np

from traffic.data import ROOT, TEST_END, TRAIN_END, VAL_END, TrafficData


def design(data, origins, sensors, gap=0):
    inputs = data.inputs(origins, sensors, gaps=gap)
    history = inputs[:, :, 0]
    calendar = inputs[:, -1, 2:]
    return np.column_stack((np.ones(len(origins)), history, calendar))


def predict(data, origins, sensors, weights, gap=0):
    return data.restored(design(data, origins, sensors, gap) @ weights, sensors)


def errors(actual, prediction):
    diff = np.asarray(prediction, dtype=np.float64) - actual
    return float(np.mean(abs(diff))), float(np.sqrt(np.mean(diff ** 2)))


def save_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = TrafficData(ROOT / "data/pems08.npz")
    train, valid, test = [data.examples(a, b) for a, b in
                          [(0, TRAIN_END), (TRAIN_END, VAL_END), (VAL_END, TEST_END)]]
    x = design(data, *train)
    y = (data.targets(*train) - data.mean[train[1], None]) / data.std[train[1], None]
    gram, xy = x.T @ x, x.T @ y
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0  # Leave the intercept unpenalized.
    validation_y = data.targets(*valid)
    candidates = []
    parameters = {}
    for alpha in (0.1, 10.0, 1000.0):
        parameters[alpha] = np.linalg.solve(gram + alpha * penalty, xy)
        mae, rmse = errors(validation_y, predict(data, *valid, parameters[alpha]))
        candidates.append(dict(alpha=alpha, validation_mae=mae, validation_rmse=rmse))
    best = min(candidates, key=lambda row: row["validation_mae"])["alpha"]
    result_dir = ROOT / "results"
    model_dir = ROOT / "models"
    for directory in (result_dir, model_dir):
        directory.mkdir(exist_ok=True)
    weights = parameters[best]
    np.savez(model_dir / "ridge.npz", weights=weights, alpha=best)
    save_table(result_dir / "ridge_tuning.csv", candidates)
    rows = []
    actual = data.targets(*test)
    for gap in (0, 1, 2, 3):
        prediction = predict(data, *test, weights, gap)
        for horizon in (0, 1, 2, 3):
            cells = slice(None) if horizon == 0 else horizon - 1
            mae, rmse = errors(actual[:, cells], prediction[:, cells])
            rows.append(dict(model="ridge", missing_steps=gap, horizon_minutes=5*horizon,
                             mae=mae, rmse=rmse, n_predictions=actual[:, cells].size))
    save_table(result_dir / "ridge_metrics.csv", rows)
    print(f"Ridge: alpha={best:g}, clean test MAE={rows[0]['mae']:.3f}")


if __name__ == "__main__":
    main()
