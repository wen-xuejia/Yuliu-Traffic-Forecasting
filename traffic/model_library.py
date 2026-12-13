"""List local checkpoints and run inference on the bundled PeMS08 benchmark."""
import hashlib
import json
from datetime import datetime, timedelta

import numpy as np
import torch

from .data import HISTORY, HORIZONS, ROOT, STATIONS, TEST_END, VAL_END, TrafficData
from .graph import GRAPH_MODELS, GraphTrafficData
from .networks import build_forecaster
from .train import predict


DATA_PATH = ROOT / "data/pems08.npz"
START = datetime(2016, 7, 1)
BUNDLED = ("gru_plain", "gru_time", "lstm_time", "gru_robust", "tcn_time",
           "transformer_time", "gcn_tcn", "gcn_tcn_self")


def is_run_id(value):
    return len(value) == 32 and all(ch in "0123456789abcdef" for ch in value)


class ModelLibrary:
    def __init__(self, runs):
        self.runs = runs
        self.data_digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    def index(self):
        if not self.runs.is_dir():
            return []
        records = []
        for folder in self.runs.iterdir():
            if not folder.is_dir() or not is_run_id(folder.name):
                continue
            try:
                with (folder / "summary.json").open(encoding="utf-8") as file:
                    summary = json.load(file)
                config = summary["model"]
                name = config["model"]
                if name not in BUNDLED or not (folder / f"{name}.pt").is_file():
                    continue
                records.append({
                    "id": folder.name, "model": name, "epoch": config["best_epoch"],
                    "compatible": summary.get("dataSha256") == self.data_digest,
                    "saved": datetime.fromtimestamp((folder / "summary.json").stat().st_mtime).isoformat(timespec="seconds"),
                    "metrics": summary.get("test"),
                })
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(records, key=lambda row: row["saved"], reverse=True)

    def forecast(self, run_id, station, stamp, gap):
        if run_id in BUNDLED:
            file = ROOT / "models" / f"{run_id}.pt"
        elif is_run_id(run_id):
            record = next((row for row in self.index() if row["id"] == run_id), None)
            if not record or not record["compatible"]:
                raise ValueError("该权重没有与项目自带 PeMS08 对应的数据校验记录。")
            file = self.runs / run_id / f"{record['model']}.pt"
        else:
            raise ValueError("请选择一个已保存的模型。")

        try:
            timestep = (datetime.fromisoformat(stamp) - START).total_seconds() / 300
            col = STATIONS.tolist().index(station)
        except (TypeError, ValueError):
            raise ValueError("请检查检测站和预测起点。") from None
        if (not timestep.is_integer() or not VAL_END - 1 <= timestep < TEST_END - HORIZONS
                or not 0 <= gap < HISTORY):
            raise ValueError("请选择测试时段内的五分钟整点，并保留至少一个有效输入。")
        origin = int(timestep)
        checkpoint = torch.load(file, weights_only=True, map_location="cpu")
        config = checkpoint["config"]
        name = config["model"]
        if name in GRAPH_MODELS:
            data = GraphTrafficData(DATA_PATH, use_neighbors=GRAPH_MODELS[name])
        else:
            data = TrafficData(DATA_PATH)
        calendar = config["calendar"]
        network = build_forecaster(config["architecture"], 6 if calendar else 2, config["hidden"])
        network.load_state_dict(checkpoint["state_dict"])
        origins, stations = np.array([origin]), np.array([col])
        prediction = predict(network, data, origins, stations, calendar, gap)[0]
        actual = data.targets(origins, stations)[0]
        return {"model": name, "station": station, "rows": [
            {"time": (START + timedelta(minutes=5 * (origin + i))).strftime("%H:%M"),
             "predicted": float(predicted), "actual": float(truth)}
            for i, (predicted, truth) in enumerate(zip(prediction, actual), start=1)
        ]}
