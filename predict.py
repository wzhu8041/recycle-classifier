"""Run inference on a single image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import Net


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("image", type=str, help="Path to an image file")
    p.add_argument("--weights", type=str, default="outputs/best_cnn.pt", help="Path to model weights")
    p.add_argument("--img_size", type=int, default=128)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(num_classes=2)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = model(x, return_probs=True).squeeze(0).cpu().tolist()

    # same class order as ImageFolder: ['O', 'R']
    idx = int(torch.tensor(probs).argmax())
    labels = ["O (Organic)", "R (Recyclable)"]

    print(f"Prediction: {labels[idx]}")
    print(f"Probabilities: O={probs[0]:.3f}, R={probs[1]:.3f}")


if __name__ == "__main__":
    main()
