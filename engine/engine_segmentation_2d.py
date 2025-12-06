import gc
import logging
from typing import Any, Tuple

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from engine.engine_utils import to_device

from loss.vesloss import VesLoss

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
    # For 2D, we might need to adjust spatial_dims in VesLoss if used, 
    # but here we assume the loss is instantiated correctly outside or inside.
    # If instantiated inside like 3d, we need to make sure it knows it's 2D.
    # For now, let's instantiate it with spatial_dims=2
    criterion = VesLoss(spatial_dims=2)

    if metric and hasattr(metric, "reset"):
        metric.reset()

    pbar = tqdm(train_loader, total=len(train_loader), desc=f"[Train 2D] Epoch {epoch}")

    for batch in pbar:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            inputs, targets = batch[:2]
        else:
            raise ValueError("Batch must be (inputs, targets)")

        inputs = to_device(inputs, device)
        targets = to_device(targets, device)

        optimizer.zero_grad()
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

    logging.info(f"[Train 2D] Epoch {epoch}  Loss: {avg_loss:.4f}  Score: {metric_score:.4f}")
    gc.collect()
    return avg_loss, metric_score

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
    criterion = VesLoss(spatial_dims=2)

    if metric and hasattr(metric, "reset"):
        metric.reset()

    with torch.no_grad():
        pbar = tqdm(val_loader, total=len(val_loader), desc=f"[Val 2D] Epoch {epoch}")
        for batch in pbar:
            inputs, targets = batch[:2]
            inputs = to_device(inputs, device)
            targets = to_device(targets, device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += loss.item()

            if metric:
                metric.update(logits, targets)

    avg_loss = total_loss / len(val_loader)
    metric_score = metric.compute() if metric else 0.0

    logging.info(f"[Val 2D] Epoch {epoch}  Loss: {avg_loss:.4f}  Score: {metric_score:.4f}")
    gc.collect()
    return avg_loss, metric_score
