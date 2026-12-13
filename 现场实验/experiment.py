"""PeMS08 experiment storage and execution. Only this directory's records are writable."""

from datetime import datetime, timezone
from functools import lru_cache
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from threading import Lock, Thread
from time import sleep
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import torch
from traffic.data import (
    ROOT,
    HISTORY,
    HORIZONS,
    STATIONS,
    TRAIN_END,
    VAL_END,
    TEST_END,
    SEED,
    TrafficData,
)
from traffic.evaluate import metric_rows, forecast as baseline_forecast
from traffic.graph import GRAPH_MODELS, GRAPH_PATH, GraphTrafficData
from traffic.networks import build_forecaster
from traffic.model_library import ModelLibrary
from traffic.train import predict, save_model, write_rows
from experiments.ridge import predict as ridge_predict
from .training import fit

HOME = Path(__file__).resolve().parent
STORE = HOME / "records"
MODELS = {
    "gru_time": ("gru", True, False),
    "gru_plain": ("gru", False, False),
    "gru_robust": ("gru", True, True),
    "lstm_time": ("lstm", True, False),
    "tcn_time": ("tcn", True, False),
    "transformer_time": ("transformer", True, False),
    **{name: ("gcn_tcn", True, True) for name in GRAPH_MODELS},
}
BUSY = Lock()
ACTIVE = {"training", "saving", "predicting", "evaluating"}
VERSION = "pems08-16sites-v1"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def dump(path, value):
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            sleep(0.015)


def read(path):
    for attempt in range(8):
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except PermissionError:
            if attempt == 7:
                raise
            sleep(0.015)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_id(key):
    if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("无效的任务标识")
    return key


def exp_dir(eid):
    return STORE / check_id(eid)


def run_dir(eid, rid):
    return exp_dir(eid) / "runs" / check_id(rid)


def dataset_files(eid):
    if eid == "benchmark" or eid.startswith("legacy-"):
        return ROOT / "data/pems08.npz", GRAPH_PATH
    folder = exp_dir(eid)
    return folder / "pems08.npz", folder / "graph.csv"


@lru_cache(maxsize=5)
def dataset(eid, model=""):
    path, graph = dataset_files(eid)
    if model in GRAPH_MODELS:
        return GraphTrafficData(path, graph, use_neighbors=GRAPH_MODELS[model])
    return TrafficData(path)


def create(data_bytes):
    eid = uuid4().hex
    folder = exp_dir(eid)
    folder.mkdir(parents=True)
    try:
        path, _ = dataset_files(eid)
        path.write_bytes(data_bytes)
        with ZipFile(path) as archive:
            if (
                archive.namelist() != ["data.npy"]
                or archive.infolist()[0].file_size > 80 * 1024**2
            ):
                raise ValueError("请选择原始 PeMS08 NPZ")
        meta = dataset(eid).metadata()
        shutil.copyfile(GRAPH_PATH, folder / "graph.csv")
        info = dict(
            id=eid,
            created=now(),
            status="loaded",
            dataset="PeMS08",
            protocol=VERSION,
            sha256=sha(path),
            graph_sha256=sha(folder / "graph.csv"),
            meta=meta,
        )
        dump(folder / "experiment.json", info)
        return info
    except Exception:
        shutil.rmtree(folder)
        raise


def experiments():
    return sorted(
        (read(p) for p in STORE.glob("*/experiment.json")),
        key=lambda x: x["created"],
        reverse=True,
    )


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def benchmark():
    meta = read(ROOT / "results/metadata.json")
    info = dict(
        id="benchmark",
        created="随项目保存的测试集基准",
        dataset="PeMS08",
        protocol=VERSION,
        sha256=meta["data_sha256"],
        graph_sha256=sha(GRAPH_PATH),
        meta=dataset("benchmark").metadata(),
    )
    metrics = []
    for filename in ["metrics", "graph_metrics", "ridge_metrics"]:
        for r in csv_rows(ROOT / "results" / (filename + ".csv")):
            if filename == "ridge_metrics" and r["missing_steps"] not in ("0", "3"):
                continue
            metrics.append(
                dict(
                    model=r["model"],
                    scenario=r.get("scenario")
                    or ("gap15" if r["missing_steps"] == "3" else "clean"),
                    horizon_min=int(r.get("horizon_min", r.get("horizon_minutes"))),
                    n=int(r.get("n", r.get("n_predictions"))),
                    mae=float(r["mae"]),
                    rmse=float(r["rmse"]),
                )
            )
    histories = csv_rows(ROOT / "results/history.csv") + csv_rows(
        ROOT / "results/graph_history.csv"
    )
    runs = []
    for model in dict.fromkeys(r["model"] for r in metrics):
        weight = ROOT / "models" / (model + (".npz" if model == "ridge" else ".pt"))
        config = (
            torch.load(weight, map_location="cpu", weights_only=True)["config"]
            if model in MODELS
            else {}
        )
        history = [
            dict(
                epoch=int(r["epoch"]),
                val_mae=float(r["val_mae"]),
                train_loss=float(r["train_loss"]),
            )
            for r in histories
            if r["model"] == model
            and int(r.get("hidden") or 32) == config.get("hidden", 32)
        ]
        runs.append(
            dict(
                id=model,
                experiment="benchmark",
                model=model,
                status="evaluated",
                device="历史记录",
                config=config,
                epochs=len(history),
                history=history,
                batches=[],
                protocol=VERSION,
                weights="models/" + weight.name if weight.exists() else None,
                metrics=[r for r in metrics if r["model"] == model],
            )
        )
    return dict(info=info, runs=runs)


def snapshot(eid):
    if eid == "benchmark":
        return benchmark()
    if eid.startswith("legacy-"):
        return legacy_snapshot(eid)
    folder = exp_dir(eid)
    return dict(
        info=read(folder / "experiment.json"),
        runs=sorted(
            (read(p) for p in folder.glob("runs/*/run.json")),
            key=lambda r: r["created"],
        ),
    )


@lru_cache(maxsize=1)
def legacy_library():
    return ModelLibrary(ROOT / "runs/web")


def legacy_records():
    return [
        r
        for r in legacy_library().index()
        if r["compatible"] and r["model"] not in GRAPH_MODELS
    ]


def legacy_snapshot(eid):
    rid = check_id(eid.removeprefix("legacy-"))
    record = next((r for r in legacy_records() if r["id"] == rid), None)
    if record is None:
        raise ValueError("旧训练记录缺少匹配的数据版本或权重")
    folder = ROOT / "runs/web" / rid
    summary = read(folder / "summary.json")
    info = dict(
        id=eid,
        created=record["saved"],
        dataset="PeMS08",
        protocol="legacy-web",
        sha256=summary["dataSha256"],
        meta=summary["data"],
    )
    model = record["model"]
    count = len(dataset("benchmark").examples(VAL_END, TEST_END)[0]) * HORIZONS
    metrics = [
        dict(
            model=model,
            scenario=s,
            horizon_min=0,
            n=count,
            mae=m["mae"],
            rmse=m["rmse"],
        )
        for s, m in summary["test"].items()
    ]
    history = [
        dict(
            epoch=int(row["epoch"]),
            train_loss=float(row["train_loss"]),
            val_mae=float(row["val_mae"]),
        )
        for row in csv_rows(folder / "history.csv")
    ]
    run = dict(
        id=rid,
        experiment=eid,
        model=model,
        protocol=info["protocol"],
        dataset_sha256=info["sha256"],
        weights=model + ".pt",
        device=summary["training"]["device"],
        status="evaluated",
        config=summary["model"],
        history=history,
        batches=[],
        metrics=metrics,
        epochs=summary["training"]["epochs"],
        finished=record["saved"],
        artifacts=["summary.json", "history.csv", model + ".pt"],
    )
    return dict(info=info, runs=[run])


def recover():
    for path in STORE.glob("*/runs/*/run.json"):
        state = read(path)
        if state["status"] in ACTIVE:
            phase = state["status"]
            action = {"predicting": "predict", "evaluating": "evaluate"}.get(
                phase, "train"
            )
            state.update(
                status="failed",
                failed_phase=phase,
                failed_action=action,
                error="服务在任务完成前退出",
                finished=now(),
            )
            state.setdefault("events", []).append(
                dict(status="failed", at=state["finished"])
            )
            dump(path, state)


def window(eid, station, origin, gap):
    if (
        station not in STATIONS.tolist()
        or not VAL_END - 1 <= origin < TEST_END - HORIZONS
        or not 0 <= gap < HISTORY
    ):
        raise ValueError("站点、测试起点或缺测步数越界")
    ds = dataset(eid)
    col = STATIONS.tolist().index(station)
    first = origin - HISTORY + 1
    obs = ds.flow[first : origin + 1, col]
    return dict(
        station=station,
        origin=origin,
        gap=gap,
        history=obs.tolist(),
        used=ds.flow[
            np.minimum(np.arange(first, origin + 1), origin - gap), col
        ].tolist(),
        truth=ds.flow[origin + 1 : origin + 1 + HORIZONS, col].tolist(),
    )


def network(file, device):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    net = build_forecaster(
        cfg["architecture"], 6 if cfg["calendar"] else 2, cfg["hidden"]
    )
    net.load_state_dict(ck["state_dict"])
    return net.to(device), cfg


def forecast_one(eid, rid, station, origin, gap):
    result = window(eid, station, origin, gap)
    t, s = np.array([origin]), np.array([STATIONS.tolist().index(station)])
    if eid == "benchmark":
        if rid not in {r["id"] for r in benchmark()["runs"]}:
            raise ValueError("未知归档模型")
        model = rid
        file = ROOT / "models" / (model + ".pt")
    elif eid.startswith("legacy-"):
        run = legacy_snapshot(eid)["runs"][0]
        if rid != run["id"]:
            raise ValueError("Run 与旧实验不匹配")
        model = run["model"]
        file = ROOT / "runs/web" / rid / run["weights"]
    else:
        folder = run_dir(eid, rid)
        state = read(folder / "run.json")
        if not state.get("weights"):
            raise ValueError("本次训练尚未保存权重")
        model = state["model"]
        file = folder / state["weights"]
        if sha(file) != state["weight_sha256"]:
            raise ValueError("保存的权重校验失败")
    ds = dataset(eid, model)
    if model in ("daily", "persistence"):
        pred = baseline_forecast(model, ds, t, s, gap, None)
    elif model == "ridge":
        with np.load(ROOT / "models/ridge.npz") as z:
            pred = ridge_predict(ds, t, s, z["weights"], gap)
    else:
        net, cfg = network(file, "cpu")
        pred = predict(net, ds, t, s, cfg["calendar"], gap)
    return dict(
        **result,
        prediction=pred[0].tolist(),
        model=model,
        run=rid,
        inference_device="cpu",
    )


def launch(eid, action, request):
    if not BUSY.acquire(blocking=False):
        raise ValueError("已有任务正在运行")
    try:
        folder = exp_dir(eid)
        info = read(folder / "experiment.json")
        if action == "train":
            model = request["model"]
            dev = request["device"]
            epochs = request["epochs"]
            if (
                model not in MODELS
                or type(epochs) != int
                or not 1 <= epochs <= 50
                or dev not in ("cpu", "cuda")
            ):
                raise ValueError("无效的训练配置")
            if dev == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA 不可用，请显式选择 CPU")
            rid = uuid4().hex
            dest = run_dir(eid, rid)
            dest.mkdir(parents=True)
            state = dict(
                id=rid,
                experiment=eid,
                created=now(),
                status="training",
                training_trace=[],
                batch_losses=[],
                model=model,
                epochs=epochs,
                dataset=info["dataset"],
                dataset_sha256=info["sha256"],
                graph_sha256=info["graph_sha256"],
                protocol=VERSION,
                history_steps=HISTORY,
                horizon_minutes=[5, 10, 15],
                split=[TRAIN_END, VAL_END, TEST_END],
                stations=STATIONS.tolist(),
                seed=SEED,
                device=dev,
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                history=[],
                batches=[],
                weights=None,
                metrics=[],
                params=dict(
                    hidden=32,
                    batch=256,
                    lr=0.003,
                    samples=24576,
                    patience=epochs + 1,
                    weight_decay=0.0001,
                    beta=0.15,
                ),
                training_config=list(MODELS[model]),
            )
            state["dataset_version"] = info["sha256"]
            state["training_device_name"] = (
                torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
            )
            state["parameters"] = {
                k: v
                for k, v in zip(
                    ("architecture", "calendar_features", "missing_augmentation"),
                    MODELS[model],
                )
            }
        else:
            rid = request["run"]
            dest = run_dir(eid, rid)
            state = read(dest / "run.json")
            required = {"predict": "trained", "evaluate": "predicted"}[action]
            retry = state["status"] == "failed" and state.get("failed_action") == action
            if state["status"] != required and not retry:
                raise ValueError("当前任务状态不允许此操作")
            state.update(
                status="predicting" if action == "predict" else "evaluating",
                error=None,
                finished=None,
            )
        state.setdefault("events", []).append(dict(status=state["status"], at=now()))
        dump(dest / "run.json", state)
        Thread(target=execute, args=(dest, state, action), daemon=True).start()
        return dict(id=rid)
    except Exception:
        BUSY.release()
        raise


def execute(dest, state, action):
    def update(**fields):
        if fields.get("status") and state["status"] != fields["status"]:
            state.setdefault("events", []).append(
                dict(status=fields["status"], at=now())
            )
        state.update(fields)
        dump(dest / "run.json", state)

    try:
        eid, model = state["experiment"], state["model"]
        def stage(key, epoch=0):
            state["training_trace"].append(dict(step=key, epoch=epoch, at=now()))
            update()

        if action == "train":
            stage("environment_ready")
        data_path, graph_path = dataset_files(eid)
        if (
            sha(data_path) != state["dataset_sha256"]
            or sha(graph_path) != state["graph_sha256"]
        ):
            raise ValueError("实验数据或路网文件与登记版本不一致")
        ds = dataset(eid, model)
        if action == "train":
            stage("data_ready")
            arch, calendar, augment = MODELS[model]

            def batch(epoch, done, total, loss):
                state["batches"].append(
                    dict(epoch=epoch, done=done, total=total, loss=loss)
                )
                update(epoch=epoch)

            def epoch(row, best):
                state["history"].append(row)
                state["training_trace"].append(dict(step="validated", epoch=row["epoch"], at=now()))
                update(best_epoch=best)

            options = SimpleNamespace(
                **state["params"], device=state["device"], epochs=state["epochs"]
            )
            cfg, weights, history = fit(
                model,
                arch,
                32,
                calendar,
                augment,
                ds,
                options,
                on_batch=batch,
                on_epoch=epoch,
                on_device=lambda evidence: update(device_evidence=evidence),
                on_stage=stage,
                on_loss=state["batch_losses"].append,
            )
            update(status="saving")
            save_model(dest, cfg, weights)
            write_rows(dest / "history.csv", history)
            write_rows(dest / "batch_loss.csv", state["batches"])
            weight = model + ".pt"
            update(
                status="trained",
                config=cfg,
                weights=weight,
                weight_sha256=sha(dest / weight),
                trained_at=now(),
                finished=now(),
            )
        elif action == "predict":
            if sha(dest / state["weights"]) != state["weight_sha256"]:
                raise ValueError("保存的权重校验失败")
            net, cfg = network(dest / state["weights"], state["device"])
            origins, stations = ds.examples(VAL_END, TEST_END)
            outputs = dict(
                origins=origins,
                station_ids=STATIONS[stations],
                truth=ds.targets(origins, stations),
            )
            for scenario, gap in [("clean", 0), ("gap15", 3)]:
                outputs[scenario] = predict(
                    net, ds, origins, stations, cfg["calendar"], gap
                )
                update(
                    predicted_scenarios=[k for k in ("clean", "gap15") if k in outputs]
                )
            tmp = dest / "predictions.tmp.npz"
            np.savez_compressed(tmp, **outputs)
            tmp.replace(dest / "predictions.npz")
            update(
                status="predicted",
                predictions="predictions.npz",
                predictions_sha256=sha(dest / "predictions.npz"),
                predicted_at=now(),
                finished=now(),
            )
        else:
            if sha(dest / state["predictions"]) != state["predictions_sha256"]:
                raise ValueError("预测文件校验失败")
            with np.load(dest / state["predictions"], allow_pickle=False) as z:
                metrics = []
                for key in ("clean", "gap15"):
                    metrics.extend(metric_rows(model, key, z["truth"], z[key]))
            write_rows(dest / "metrics.csv", metrics)
            update(status="evaluated", metrics=metrics, finished=now())
    except Exception as exc:
        import traceback

        traceback.print_exc()
        update(status="failed", failed_action=action, error=str(exc), finished=now())
    finally:
        BUSY.release()
