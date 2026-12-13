"""Run from the project root with python -m traffic.train."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ROOT, SEED, TRAIN_END, VAL_END, TrafficData
from .networks import build_forecaster


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predict(model, data, origins, sensors, calendar, gaps, batch_size=2048):
    model.eval()
    output = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(origins), batch_size):
            sl = slice(start, start + batch_size)
            batch = data.inputs(origins[sl], sensors[sl], gaps, calendar)
            predicted = model(torch.from_numpy(batch).to(device)).cpu().numpy()
            output.append(data.restored(predicted, sensors[sl]))
    return np.concatenate(output)


def fit(name, architecture, hidden, calendar, augment, data, options, *, on_epoch=None, on_batch=None):
    torch.manual_seed(SEED)
    shuffle = np.random.default_rng(SEED)
    masks = np.random.default_rng(SEED + 1)
    model = build_forecaster(architecture, 6 if calendar else 2, hidden).to(options.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=1e-4)
    origins, sensors = data.examples(0, TRAIN_END)
    val_t, val_s = data.examples(TRAIN_END, VAL_END)
    val_y = data.targets(val_t, val_s)
    best_error, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, options.epochs + 1):
        model.train()
        # Each bounded epoch samples from the complete training timeline without replacement.
        selected = shuffle.choice(len(origins), size=min(options.samples, len(origins)), replace=False)
        loss_sum = 0.0
        reported_loss = 0.0
        reported_samples = 0
        for start in range(0, len(selected), options.batch):
            rows = selected[start:start + options.batch]
            t, s = origins[rows], sensors[rows]
            gaps = 0
            if augment:
                gaps = np.where(masks.random(len(rows)) < 0.4, masks.integers(1, 7, len(rows)), 0)
            inputs = torch.from_numpy(data.inputs(t, s, gaps, calendar)).to(options.device)
            labels = (data.targets(t, s) - data.mean[s, None]) / data.std[s, None]
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(inputs), torch.from_numpy(labels).to(options.device), beta=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(rows)
            complete = start + len(rows)
            if on_batch and (start // options.batch % 8 == 0 or complete == len(selected)):
                mean_loss = (loss_sum - reported_loss) / (complete - reported_samples)
                on_batch(epoch, complete, len(selected), mean_loss)
                reported_loss = loss_sum
                reported_samples = complete
        val_hat = predict(model, data, val_t, val_s, calendar, 0)
        val_error = float(np.abs(val_y - val_hat).mean(dtype=np.float64))
        history.append(dict(model=name, hidden=hidden, epoch=epoch,
                            train_loss=loss_sum / len(selected), val_mae=val_error))
        print(f"{name:12s} h={hidden:2d} epoch={epoch:02d}  val MAE={val_error:.3f}", flush=True)
        if val_error < best_error:
            best_error, best_epoch = val_error, epoch
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if on_epoch:
            on_epoch(history[-1], best_epoch)
        if epoch - best_epoch >= options.patience:
            break
    config = dict(model=name, architecture=architecture, hidden=hidden, calendar=calendar,
                  augmentation=augment, best_epoch=best_epoch, val_mae=best_error)
    return config, best_state, history


def save_model(folder, config, state):
    name = config["model"]
    torch.save({"config": config, "state_dict": state}, folder / f"{name}.pt")
    np.savez_compressed(folder / f"{name}.npz", **{key: value.numpy() for key, value in state.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pems08.npz")
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for results/ and models/")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples", type=int, default=24576, help="Random training windows per epoch")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--patience", type=int, default=4)
    options = parser.parse_args()
    if min(options.epochs, options.samples, options.batch, options.threads, options.patience) < 1:
        parser.error("Training counts and thread count must be positive")
    if options.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this PyTorch installation. Select --device cpu.")
    start_time = time.monotonic()
    torch.set_num_threads(options.threads)
    torch.set_num_interop_threads(1)
    if options.device == "cpu":
        torch.use_deterministic_algorithms(True)
    data = TrafficData(options.data)
    results, models = options.output / "results", options.output / "models"
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    details = data.metadata()
    details.update(data_sha256=hashlib.sha256(options.data.read_bytes()).hexdigest(),
                   python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                   device=options.device, threads=options.threads, epochs_max=options.epochs,
                   train_samples_per_epoch=options.samples, batch=options.batch, lr=options.lr,
                   patience=options.patience, weight_decay=1e-4, loss_beta=0.15,
                   optimizer="AdamW", augmentation_probability=0.4, augmentation_max_gap=6,
                   validation_criterion="minimum clean pooled validation MAE in original units",
                   width_candidates=[16, 32])
    write_json(results / "metadata.json", details)
    candidates, all_history = [], []
    for width in details["width_candidates"]:
        config, state, history = fit("gru_time", "gru", width, True, False, data, options)
        candidates.append((config, state))
        all_history.extend(history)
    winner, state = min(candidates, key=lambda pair: pair[0]["val_mae"])
    save_model(models, winner, state)
    write_rows(results / "tuning.csv", [dict(**cfg, selected=cfg == winner) for cfg, _ in candidates])
    configs = {"gru_time": winner}
    for name, arch, cal, aug in [("gru_robust", "gru", True, True), ("gru_plain", "gru", False, False),
                                 ("lstm_time", "lstm", True, False)]:
        config, state, history = fit(name, arch, winner["hidden"], cal, aug, data, options)
        all_history.extend(history)
        configs[name] = config
        save_model(models, config, state)
        write_rows(results / "history.csv", all_history)
    details.update(model_configs=configs, training_elapsed_seconds=round(time.monotonic() - start_time, 2))
    write_json(results / "metadata.json", details)
    from .evaluate import evaluate
    evaluate(data, options.output)


if __name__ == "__main__":
    main()
