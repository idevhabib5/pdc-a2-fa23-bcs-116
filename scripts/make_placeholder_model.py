"""Create a tiny random ResNet-50 head checkpoint for local Docker smoke tests only.
Replace with real Kaggle model.pt before grading."""
from pathlib import Path

import torch
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "model.pt"


def main() -> None:
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 101)
    torch.save(model.state_dict(), OUT)
    print("Wrote", OUT, "size_mb=", OUT.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
