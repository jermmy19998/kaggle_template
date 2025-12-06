import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from typing import Optional


def create_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    sampler: Optional[DistributedSampler] = None,
    persistent_workers: Optional[bool] = None,
):
    if persistent_workers is None:
        persistent_workers = num_workers > 0

    if sampler is not None:
        shuffle = False

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
    )
    return dataloader


def build_train_val_dataloaders(
    train_dataset,
    val_dataset,
    batch_size: int,
    val_batch_size: int,
    num_workers: int,
    distributed: bool = False,
):
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        train_sampler = None
        val_sampler = None

    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=not distributed,
        num_workers=num_workers,
        sampler=train_sampler,
        drop_last=True,
    )

    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        sampler=val_sampler,
        drop_last=False,
    )

    return train_loader, val_loader
