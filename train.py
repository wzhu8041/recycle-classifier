"""Train the Organic vs Recyclable CNN.

This script mirrors the original Colab notebook training loop:
- Resize images to 128x128
- Train/val split from TRAIN folder
- CrossEntropyLoss + SGD(lr=0.01)
- Save best weights by validation loss to outputs/best_cnn.pt

Example:
  python train.py --data_root /path/to/DATASET

If you want to download via KaggleHub:
  python train.py --download_kaggle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.data import find_train_test_dirs, make_dataloaders
from src.model import Net


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=None, help="Root folder containing TRAIN/TEST (or a parent folder that contains them).")
    p.add_argument("--download_kaggle", action="store_true", help="Download dataset via kagglehub (techsash/waste-classification-data).")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--out", type=str, default="outputs/best_cnn.pt")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.download_kaggle:
        import kagglehub
        path = kagglehub.dataset_download("techsash/waste-classification-data")
        root = Path(path)
    else:
        if args.data_root is None:
            raise SystemExit("Provide --data_root or use --download_kaggle")
        root = Path(args.data_root)

    train_dir, test_dir = find_train_test_dirs(root)

    train_loader, val_loader, _ = make_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        batch_size=args.batch_size,
        val_frac=args.val_frac,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = np.inf

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss <= best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_path)

    print(f"\nSaved best model to: {out_path} (best val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
