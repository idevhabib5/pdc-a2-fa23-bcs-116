"""
Food-101 multi-GPU training kernel for CSC334 Assignment 2 (FA23-BCS-116).

First run: ImageNet-pretrained ResNet-50 on full train.txt for 15-20 epochs (T4 x2).
Retrain: load checkpoint, 5 epochs on new batch + 30k random train.txt images.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

STUDENT_ID = "FA23-BCS-116"
SEED = 1927951798
NUM_CLASSES = 101
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 2
FIRST_EPOCHS = 18
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30_000
LR = 1e-3
WEIGHT_DECAY = 1e-4

# Kaggle input roots (dataset slug folders).
INPUT_ROOT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
REPO_ROOT = Path("/kaggle/working/repo")  # optional cloned splits
OUT_MODEL = WORKING / "model.pt"
OUT_METRICS = WORKING / "metrics.json"
OUT_CLASSES = WORKING / "classes.txt"
OUT_SPEEDUP = WORKING / "speedup.json"


def find_food101() -> Path:
    candidates = [
        INPUT_ROOT / "food-101" / "food-101",
        INPUT_ROOT / "food-101",
        INPUT_ROOT / "dansbecker-food-101" / "food-101",
        INPUT_ROOT / "dansbecker-food-101",
    ]
    for p in candidates:
        if (p / "images").exists() or (p / "meta").exists():
            # Some uploads nest an extra food-101 folder.
            if (p / "images").exists():
                return p
            nested = p / "food-101"
            if (nested / "images").exists():
                return nested
    # Fallback: search
    for p in INPUT_ROOT.rglob("images"):
        if p.is_dir() and (p.parent / "meta").exists():
            return p.parent
    raise FileNotFoundError("Food-101 dataset not found under /kaggle/input")


def find_checkpoint_dir() -> Path | None:
    for name in (
        "fa23-bcs-116-food101-checkpoints",
        "food101-checkpoints",
        "checkpoints",
    ):
        p = INPUT_ROOT / name
        if p.exists():
            return p
    # Any folder containing model.pt besides food-101
    for p in INPUT_ROOT.rglob("model.pt"):
        if "food-101" not in str(p).lower():
            return p.parent
    return None


def find_batch_csv() -> Path | None:
    for name in (
        "fa23-bcs-116-food101-batches",
        "food101-batches",
        "batches",
    ):
        d = INPUT_ROOT / name
        if d.exists():
            csvs = sorted(d.glob("*.csv"))
            if csvs:
                return csvs[-1]
    csvs = [p for p in INPUT_ROOT.rglob("batch_*.csv")]
    return sorted(csvs)[-1] if csvs else None


def find_split_file(name: str) -> Path:
    """Prefer repo splits uploaded with the kernel / dataset."""
    script_dir = Path(__file__).resolve().parent if "__file__" in dir() else Path(".")
    candidates = [
        script_dir / name,
        WORKING / name,
        Path("/kaggle/working") / name,
        Path(".") / name,
        REPO_ROOT / name,
    ]
    ckpt = find_checkpoint_dir()
    if ckpt:
        candidates.insert(0, ckpt / name)
    batch_root = INPUT_ROOT / "fa23-bcs-116-food101-batches"
    if batch_root.exists():
        candidates.append(batch_root / name)
    # Also look for splits next to kernel source (when pushed with train.txt)
    for p in Path("/kaggle/working").glob(f"**/{name}"):
        candidates.append(p)
    kernel_src = Path("/kaggle/working")
    # kernel files are copied to /kaggle/working on run
    for base in [Path("/kaggle/usr/lib"), Path("/tmp"), Path(".")]:
        candidates.append(base / name)

    # Search input datasets for train.txt packaged with checkpoints/batches
    for p in INPUT_ROOT.rglob(name):
        candidates.append(p)

    for c in candidates:
        if c.exists() and c.is_file():
            return c
    raise FileNotFoundError(f"{name} not found. Package train.txt/test.txt with the kernel or checkpoint dataset.")


class Food101Dataset(Dataset):
    def __init__(self, ids: list[str], labels: list[int], img_root: Path, train: bool):
        self.ids = ids
        self.labels = labels
        self.img_root = img_root
        if train:
            self.tf = transforms.Compose(
                [
                    transforms.RandomResizedCrop(IMG_SIZE),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(0.2, 0.2, 0.2),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.tf = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(IMG_SIZE),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        rel = self.ids[idx]
        path = self.img_root / f"{rel}.jpg"
        img = Image.open(path).convert("RGB")
        return self.tf(img), self.labels[idx]


def load_classes(food_dir: Path) -> list[str]:
    classes_file = food_dir / "meta" / "classes.txt"
    classes = [ln.strip() for ln in classes_file.read_text().splitlines() if ln.strip()]
    assert len(classes) == NUM_CLASSES
    return classes


def ids_to_labels(ids: list[str], class_to_idx: dict[str, int]) -> list[int]:
    return [class_to_idx[i.split("/")[0]] for i in ids]


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def unwrap_state_dict(state):
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cleaned = {}
    for k, v in state.items():
        cleaned[k[7:] if k.startswith("module.") else k] = v
    return cleaned


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def train_one_epoch(model, loader, optim, criterion, device) -> float:
    model.train()
    running = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optim.step()
        running += loss.item() * y.size(0)
        n += y.size(0)
    return running / max(n, 1)


def time_one_epoch(model, loader, optim, criterion, device) -> float:
    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.time()
    train_one_epoch(model, loader, optim, criterion, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.time() - t0


def detect_batch_name(batch_csv: Path | None) -> str:
    if batch_csv is None:
        return "none"
    return batch_csv.stem  # batch_01


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)

    n_gpus = torch.cuda.device_count()
    print(f"GPU count: {n_gpus}")
    print(f"torch.cuda.is_available={torch.cuda.is_available()}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    try:
        import subprocess

        print(subprocess.getoutput("nvidia-smi || true"))
    except Exception as exc:  # noqa: BLE001
        print("nvidia-smi failed:", exc)
    if n_gpus < 1:
        raise RuntimeError(
            "No GPU visible. Enable GPU/T4x2 on the kernel (accelerator=NvidiaTeslaT4) "
            "and ensure the Kaggle account is phone-verified with GPU quota remaining."
        )
    device = torch.device("cuda")

    food_dir = find_food101()
    img_root = food_dir / "images"
    classes = load_classes(food_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    OUT_CLASSES.write_text("\n".join(classes))

    train_ids = [ln.strip() for ln in find_split_file("train.txt").read_text().splitlines() if ln.strip()]
    test_ids = [ln.strip() for ln in find_split_file("test.txt").read_text().splitlines() if ln.strip()]
    print(f"train={len(train_ids)} test={len(test_ids)}")

    ckpt_dir = find_checkpoint_dir()
    ckpt_path = None
    if ckpt_dir:
        cand = ckpt_dir / "model.pt"
        if cand.exists() and cand.stat().st_size > 1000:
            ckpt_path = cand

    batch_csv = find_batch_csv()
    is_retrain = ckpt_path is not None
    print(f"mode={'retrain' if is_retrain else 'first'} checkpoint={ckpt_path} batch={batch_csv}")

    prev_metrics = {
        "accuracy": 0.0,
        "model_version": "build-0",
        "trained_on_batch": "none",
        "gpus": 2,
        "train_minutes": 0.0,
        "student_id": STUDENT_ID,
    }
    if ckpt_dir and (ckpt_dir / "metrics.json").exists():
        prev_metrics.update(json.loads((ckpt_dir / "metrics.json").read_text()))

    build_num = os.environ.get("BUILD_NUMBER") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or "1"
    # Prefer explicit BUILD_NUMBER file if Jenkins uploaded it
    for bp in [WORKING / "BUILD_NUMBER", Path("/kaggle/working/BUILD_NUMBER")]:
        if bp.exists():
            build_num = bp.read_text().strip()
            break
    # Also check batch dataset
    if ckpt_dir and (ckpt_dir / "BUILD_NUMBER").exists():
        build_num = (ckpt_dir / "BUILD_NUMBER").read_text().strip()

    if is_retrain:
        # New batch + 30k random train images
        assert batch_csv is not None, "Retrain requires a batch CSV"
        df = pd.read_csv(batch_csv)
        batch_ids = [str(x).strip() for x in df["image_id"].tolist()]
        # Prefer label column for class
        if "label" in df.columns:
            batch_labels = [class_to_idx[str(x).strip()] for x in df["label"].tolist()]
        else:
            batch_labels = ids_to_labels(batch_ids, class_to_idx)

        extra = list(train_ids)
        random.Random(SEED + int(build_num) if str(build_num).isdigit() else SEED).shuffle(extra)
        extra = extra[:RETRAIN_EXTRA]
        train_ids_use = batch_ids + extra
        train_labels = batch_labels + ids_to_labels(extra, class_to_idx)
        epochs = RETRAIN_EPOCHS
        model = build_model(NUM_CLASSES, pretrained=False)
        model.load_state_dict(unwrap_state_dict(torch.load(ckpt_path, map_location="cpu")))
        trained_on_batch = detect_batch_name(batch_csv)
        model_version = f"build-{build_num}"
    else:
        train_ids_use = train_ids
        train_labels = ids_to_labels(train_ids_use, class_to_idx)
        epochs = FIRST_EPOCHS
        model = build_model(NUM_CLASSES, pretrained=True)
        trained_on_batch = "none"
        model_version = f"build-{build_num}"

    train_ds = Food101Dataset(train_ids_use, train_labels, img_root, train=True)
    test_ds = Food101Dataset(test_ids, ids_to_labels(test_ids, class_to_idx), img_root, train=False)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    # Smaller loader for 1 vs 2 GPU timing (first run only)
    timing_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    criterion = nn.CrossEntropyLoss()

    # Speedup measurement on first run
    if not is_retrain and n_gpus >= 2:
        print("Timing 1-GPU vs 2-GPU single epoch...")
        m1 = build_model(NUM_CLASSES, pretrained=True).to(device)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        t1 = time_one_epoch(m1, timing_loader, opt1, criterion, device)
        del m1, opt1
        torch.cuda.empty_cache()

        m2 = build_model(NUM_CLASSES, pretrained=True)
        m2 = nn.DataParallel(m2).to(device)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        t2 = time_one_epoch(m2, timing_loader, opt2, criterion, device)
        del m2, opt2
        torch.cuda.empty_cache()
        speedup = {
            "one_gpu_epoch_seconds": t1,
            "two_gpu_epoch_seconds": t2,
            "speedup": (t1 / t2) if t2 > 0 else 0.0,
        }
        OUT_SPEEDUP.write_text(json.dumps(speedup, indent=2))
        print("speedup:", speedup)

    if n_gpus > 1:
        model = nn.DataParallel(model)
    model = model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    t_start = time.time()
    for ep in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optim, criterion, device)
        sched.step()
        print(f"epoch {ep}/{epochs} loss={loss:.4f}")
    train_minutes = (time.time() - t_start) / 60.0

    acc = evaluate(model, test_loader, device)
    print(f"test_accuracy={acc:.4f} train_minutes={train_minutes:.2f}")

    # Save CPU state_dict without DataParallel prefix
    to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(to_save, OUT_MODEL)

    # Preserve first-run gpus / train_minutes on retrain
    if is_retrain:
        gpus = int(prev_metrics.get("gpus", 2))
        train_minutes_out = float(prev_metrics.get("train_minutes", train_minutes))
    else:
        gpus = int(n_gpus)
        train_minutes_out = float(train_minutes)

    metrics = {
        "accuracy": round(float(acc), 4),
        "model_version": model_version,
        "trained_on_batch": trained_on_batch,
        "gpus": gpus,
        "train_minutes": round(train_minutes_out, 1),
        "student_id": STUDENT_ID,
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2))
    print("Wrote", OUT_MODEL, OUT_METRICS)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
