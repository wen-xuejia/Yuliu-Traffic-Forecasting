"""Train and evaluate TCN, Transformer and the PeMS08 road-graph ablation."""
import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from traffic.data import ROOT, STATIONS, TEST_END, VAL_END, TrafficData
from traffic.graph import GRAPH_MODELS, GRAPH_PATH, GraphTrafficData
from traffic.networks import build_forecaster
from traffic.train import fit, predict, save_model, write_json, write_rows


MODELS = {
    "tcn_time": ("tcn", False),
    "transformer_time": ("transformer", False),
    **{name: ("gcn_tcn", True) for name in GRAPH_MODELS},
}


def score(target, forecast):
    error = np.asarray(forecast, dtype=np.float64) - target
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pems08.npz")
    parser.add_argument("--graph", type=Path, default=GRAPH_PATH)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    data = TrafficData(args.data)
    graph = GraphTrafficData(args.data, args.graph)
    self_graph = GraphTrafficData(args.data, args.graph, use_neighbors=False)
    np.testing.assert_array_equal(graph.flow, data.flow)
    np.testing.assert_array_equal(graph.mean, data.mean)
    np.testing.assert_array_equal(graph.std, data.std)
    origins, sensors = data.examples(VAL_END, TEST_END)
    target = data.targets(origins, sensors)
    options = SimpleNamespace(device="cpu", epochs=args.epochs, samples=24576, batch=256,
                              lr=0.003, patience=4)
    for subdir in ("models", "results", "demo"):
        (args.output / subdir).mkdir(parents=True, exist_ok=True)

    metrics, history, configs = [], [], {}
    for name, (arch, augment) in MODELS.items():
        dataset = {"gcn_tcn": graph, "gcn_tcn_self": self_graph}.get(name, data)
        start = monotonic()
        config, weights, rows = fit(name, arch, 32, True, augment, dataset, options)
        save_model(args.output / "models", config, weights)
        model = build_forecaster(arch, 6, 32)
        model.load_state_dict(weights)
        configs[name] = {**config, "seconds": round(monotonic() - start, 2),
                         "parameters": sum(parameter.numel() for parameter in model.parameters())}
        history.extend(rows)
        for scenario, gap in (("clean", 0), ("gap15", 3)):
            forecasts = predict(model, dataset, origins, sensors, True, gap)
            for minutes, cols in ((0, slice(None)), (5, 0), (10, 1), (15, 2)):
                values = target[:, cols]
                mae, rmse = score(values, forecasts[:, cols])
                metrics.append(dict(model=name, scenario=scenario, horizon_min=minutes,
                                    n=values.size, mae=mae, rmse=rmse))
            print(f"{name} {scenario}: MAE={metrics[-4]['mae']:.3f} RMSE={metrics[-4]['rmse']:.3f}", flush=True)

    topology = graph.metadata()["graph"]
    payload = {
        "contextStations": topology["contextStations"],
        "targetStations": len(STATIONS),
        "targetLinks": sum(map(len, topology["neighbors"].values())),
        "epochs": args.epochs, "models": configs, "metrics": metrics,
    }
    write_rows(args.output / "results/graph_history.csv", history)
    write_rows(args.output / "results/graph_metrics.csv", metrics)
    write_json(args.output / "results/graph_summary.json", payload)
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (args.output / "demo/graph-results.js").write_text(f"window.GRAPH_RESULTS={encoded};\n", encoding="utf-8")


if __name__ == "__main__":
    main()
