"""Data utilities for the Kaggle waste-classification dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def default_transforms(img_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


def find_train_test_dirs(root: Path) -> Tuple[Path, Path]:
    """Find TRAIN and TEST folders even if nested."""
    train_dir = next((p for p in root.rglob("*") if p.is_dir() and p.name.upper() == "TRAIN"), None)
    test_dir = next((p for p in root.rglob("*") if p.is_dir() and p.name.upper() == "TEST"), None)
    if train_dir is None or test_dir is None:
        raise FileNotFoundError("Couldn't find TRAIN/TEST folders under: " + str(root))
    return train_dir, test_dir


def make_dataloaders(
    train_dir: Path,
    test_dir: Path,
    batch_size: int = 32,
    val_frac: float = 0.15,
    img_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders."""

    tfm = default_transforms(img_size=img_size)
    full_train = datasets.ImageFolder(str(train_dir), transform=tfm)
    test_ds = datasets.ImageFolder(str(test_dir), transform=tfm)

    val_size = int(len(full_train) * val_frac)
    train_size = len(full_train) - val_size

    train_ds, val_ds = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, val_loader, test_loader
