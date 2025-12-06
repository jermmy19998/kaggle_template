import gc
import logging
from typing import Any, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from engine.engine_utils import to_device
from torch.optim import Optimizer
from torch.cuda.amp import autocast, GradScaler

from loss.vesloss import VesLoss
from metric.metric import score


# ============================================================
# Train
# ============================================================
def train_one_epoch(
    cfg: Any,
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    device: torch.device,
    epoch: int,
    scheduler: Any = None,
    metric: Any = None
) -> Tuple[float, float]:

    model.train()
    total_loss = 0.0
    criterion = VesLoss()

    if metric and hasattr(metric, "reset"):
        metric.reset()

    # AMP scaler
    scaler = GradScaler() if getattr(cfg, "amp", False) else None

    pbar = tqdm(train_loader, total=len(train_loader), desc=f"[Train] Epoch {epoch}")

    for batch in pbar:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            inputs, targets = batch[:2]
        else:
            raise ValueError("Batch must be (inputs, targets)")

        inputs = to_device(inputs, device)
        targets = to_device(targets, device)
        optimizer.zero_grad()

        # ---------------------------
        # FP16 AMP ON
        # ---------------------------
        if scaler is not None:
            with autocast():
                logits = model(inputs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # ---------------------------
            # FP32
            # ---------------------------
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        if scheduler:
            scheduler.step()

        total_loss += loss.item()

        if metric:
            metric.update(logits, targets)

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(train_loader)
    metric_score = metric.compute() if metric else 0.0

    logging.info(f"[Train] Epoch {epoch}  Loss: {avg_loss:.4f}  Score: {metric_score:.4f}")

    gc.collect()
    return avg_loss, metric_score


# ============================================================
# Validation
# ============================================================
def validate_one_epoch(
    cfg: Any,
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    epoch: int,
    metric: Any = None
) -> Tuple[float, float]:

    model.eval()
    total_loss = 0.0
    criterion = VesLoss()

    if metric and hasattr(metric, "reset"):
        metric.reset()

    use_amp = getattr(cfg, "amp", False)

    with torch.no_grad():
        pbar = tqdm(val_loader, total=len(val_loader), desc=f"[Val] Epoch {epoch}")

        for batch in pbar:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                inputs, targets = batch[:2]
            else:
                raise ValueError("Batch must be (inputs, targets)")

            inputs = inputs.to(device)
            targets = targets.to(device)

            if use_amp:
                with autocast():
                    logits = model(inputs)
                    loss = criterion(logits, targets)
            else:
                logits = model(inputs)
                loss = criterion(logits, targets)

            total_loss += loss.item()

            if metric:
                metric.update(logits, targets)

    avg_loss = total_loss / len(val_loader)
    metric_score = metric.compute() if metric else 0.0

    logging.info(f"[Val] Epoch {epoch}  Loss: {avg_loss:.4f}  Score: {metric_score:.4f}")

    gc.collect()
    return avg_loss, metric_score
