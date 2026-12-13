"""Isolated copy of traffic.train.fit with a first-update device observation."""

import numpy as np
import torch
from torch.nn import functional as F
from traffic.data import SEED, TRAIN_END, VAL_END
from traffic.networks import build_forecaster
from traffic.train import predict


def device_evidence(model, optimizer, inputs, labels, previous):
    # AdamW may intentionally keep scalar step counters on the host.
    def devices(tensors):
        return sorted({str(t.device) for t in tensors})

    params = list(model.parameters())
    states = list(optimizer.state.values())
    device = inputs.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    evidence = {
        "parameters": devices(params),
        "inputs": str(device),
        "labels": str(labels.device),
        "gradients": devices(p.grad for p in params if p.grad is not None),
        "optimizer": type(optimizer).__name__,
        "optimizer_parameters": devices(
            p for g in optimizer.param_groups for p in g["params"]
        ),
        "exp_avg": devices(s["exp_avg"] for s in states),
        "exp_avg_sq": devices(s["exp_avg_sq"] for s in states),
        "step_counter": devices(s["step"] for s in states),
        "trainable_tensors": len(params),
        "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
        "gradient_tensors": sum(p.grad is not None for p in params),
        "optimizer_state_tensors": len(states),
        "update_max": float((model.head.weight.detach() - previous).abs().max()),
        "allocated_bytes": torch.cuda.memory_allocated(device)
        if device.type == "cuda"
        else 0,
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
    }
    if evidence["labels"] != str(device) or any(
        evidence[k] != [str(device)]
        for k in (
            "parameters",
            "gradients",
            "optimizer_parameters",
            "exp_avg",
            "exp_avg_sq",
        )
    ):
        raise RuntimeError("Device mismatch during real AdamW update")
    if (
        evidence["gradient_tensors"] != len(params)
        or len(states) != len(params)
        or evidence["update_max"] <= 0
    ):
        raise RuntimeError("Expected an AdamW update for the trainable model")
    return evidence


def fit(
    name,
    architecture,
    hidden,
    calendar,
    augment,
    data,
    options,
    *,
    on_epoch=None,
    on_batch=None,
    on_device=None,
    on_stage=None,
    on_loss=None,
):
    torch.manual_seed(SEED)
    shuffle = np.random.default_rng(SEED)
    masks = np.random.default_rng(SEED + 1)
    model = build_forecaster(architecture, 6 if calendar else 2, hidden).to(
        options.device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=1e-4)
    origins, sensors = data.examples(0, TRAIN_END)
    val_t, val_s = data.examples(TRAIN_END, VAL_END)
    val_y = data.targets(val_t, val_s)
    best_error, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, options.epochs + 1):
        model.train()
        if on_stage:
            on_stage("optimizing", epoch)
        # Each bounded epoch samples from the complete training timeline without replacement.
        selected = shuffle.choice(
            len(origins), size=min(options.samples, len(origins)), replace=False
        )
        loss_sum = 0.0
        reported_loss = 0.0
        reported_samples = 0
        for start in range(0, len(selected), options.batch):
            rows = selected[start : start + options.batch]
            t, s = origins[rows], sensors[rows]
            gaps = 0
            if augment:
                gaps = np.where(
                    masks.random(len(rows)) < 0.4, masks.integers(1, 7, len(rows)), 0
                )
            inputs = torch.from_numpy(data.inputs(t, s, gaps, calendar)).to(
                options.device
            )
            labels = (data.targets(t, s) - data.mean[s, None]) / data.std[s, None]
            optimizer.zero_grad(set_to_none=True)
            target_tensor = torch.from_numpy(labels).to(options.device)
            loss = F.smooth_l1_loss(model(inputs), target_tensor, beta=0.15)
            if on_stage and epoch == 1 and start == 0:
                on_stage("forward_done", epoch)
            loss.backward()
            if on_stage and epoch == 1 and start == 0:
                on_stage("backward_done", epoch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            verify_step = epoch == 1 and start == 0 and on_device is not None
            if verify_step:
                parameter = model.head.weight
                previous = parameter.detach().clone()
            optimizer.step()
            if on_stage and epoch == 1 and start == 0:
                on_stage("update_done", epoch)
            if verify_step:
                on_device(
                    device_evidence(model, optimizer, inputs, target_tensor, previous)
                )
            batch_value = float(loss.detach())
            if on_loss:
                on_loss(batch_value)
            loss_sum += batch_value * len(rows)
            complete = start + len(rows)
            if on_batch and (
                start // options.batch % 8 == 0 or complete == len(selected)
            ):
                mean_loss = (loss_sum - reported_loss) / (complete - reported_samples)
                on_batch(epoch, complete, len(selected), mean_loss)
                reported_loss = loss_sum
                reported_samples = complete
        if on_stage:
            on_stage("validating", epoch)
        val_hat = predict(model, data, val_t, val_s, calendar, 0)
        val_error = float(np.abs(val_y - val_hat).mean(dtype=np.float64))
        history.append(
            dict(
                model=name,
                hidden=hidden,
                epoch=epoch,
                train_loss=loss_sum / len(selected),
                val_mae=val_error,
            )
        )
        print(
            f"{name:12s} h={hidden:2d} epoch={epoch:02d}  val MAE={val_error:.3f}",
            flush=True,
        )
        if val_error < best_error:
            best_error, best_epoch = val_error, epoch
            best_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in model.state_dict().items()
            }
        if on_epoch:
            on_epoch(history[-1], best_epoch)
        if epoch - best_epoch >= options.patience:
            break
    config = dict(
        model=name,
        architecture=architecture,
        hidden=hidden,
        calendar=calendar,
        augmentation=augment,
        best_epoch=best_epoch,
        val_mae=best_error,
    )
    return config, best_state, history
