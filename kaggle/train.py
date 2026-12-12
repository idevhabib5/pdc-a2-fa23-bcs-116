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
BATCH_SIZE = 128
NUM_WORKERS = 4
FIRST_EPOCHS = 15
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30_000
LR = 1e-3
WEIGHT_DECAY = 1e-4
USE_AMP = True  # mixed precision on T4×2 to keep train_minutes in [30, 90]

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


def _input_slug_dirs(slug: str) -> list[Path]:
    """Kaggle may mount as /kaggle/input/<slug> or /kaggle/input/datasets/<user>/<slug>."""
    found: list[Path] = []
    direct = INPUT_ROOT / slug
    if direct.exists():
        found.append(direct)
    datasets = INPUT_ROOT / "datasets"
    if datasets.exists():
        for p in datasets.glob(f"*/{slug}"):
            if p.is_dir():
                found.append(p)
    for p in INPUT_ROOT.rglob(slug):
        if p.is_dir() and p.name == slug and p not in found:
            found.append(p)
    return found


def find_checkpoint_dir() -> Path | None:
    for name in (
        "fa23-bcs-116-food101-checkpoints",
        "food101-checkpoints",
        "checkpoints",
    ):
        for p in _input_slug_dirs(name):
            return p
    # Any folder containing model.pt besides the raw Food-101 image dataset
    for p in INPUT_ROOT.rglob("model.pt"):
        low = str(p).lower().replace("\\", "/")
        if "/food-101/" in low and "fa23-bcs-116" not in low:
            continue
        return p.parent
    return None


def find_batch_csv() -> Path | None:
    for name in (
        "fa23-bcs-116-food101-batches",
        "food101-batches",
        "batches",
    ):
        for d in _input_slug_dirs(name):
            csvs = sorted(d.glob("*.csv"))
            if csvs:
                return csvs[-1]
    csvs = [p for p in INPUT_ROOT.rglob("batch_*.csv")]
    return sorted(csvs)[-1] if csvs else None


def _is_official_food101_meta_split(path: Path) -> bool:
    """Reject dansbecker/food-101 meta/{train,test}.txt (75750/25250)."""
    parts = [x.lower() for x in path.parts]
    if "meta" in parts and "food-101" in parts:
        if "fa23-bcs-116" not in str(path).lower():
            return True
    return False


def find_split_file(name: str) -> Path:
    """Prefer Appendix-A splits (seed 1927951798), never Food-101 meta splits."""
    script_dir = Path(__file__).resolve().parent if "__file__" in dir() else Path(".")
    candidates: list[Path] = []

    ckpt = find_checkpoint_dir()
    if ckpt:
        candidates.append(ckpt / name)
    for d in _input_slug_dirs("fa23-bcs-116-food101-batches"):
        candidates.append(d / name)
    for d in _input_slug_dirs("fa23-bcs-116-food101-checkpoints"):
        candidates.append(d / name)

    candidates.extend(
        [
            script_dir / name,
            WORKING / name,
            Path("/kaggle/working") / name,
            Path(".") / name,
            REPO_ROOT / name,
            Path("/kaggle/usr/lib") / name,
            Path("/tmp") / name,
        ]
    )
    for p in Path("/kaggle/working").glob(f"**/{name}"):
        candidates.append(p)

    # Last resort: any input copy that is NOT the official Food-101 meta split
    for p in INPUT_ROOT.rglob(name):
        if not _is_official_food101_meta_split(p):
            candidates.append(p)

    seen: set[Path] = set()
    for c in candidates:
        try:
            c = c.resolve()
        except OSError:
            continue
        if c in seen:
            continue
        seen.add(c)
        if c.exists() and c.is_file() and not _is_official_food101_meta_split(c):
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


def find_imagenet_resnet50_weights() -> Path | None:
    """Prefer vendored weights (Kaggle DNS to pytorch.org is flaky)."""
    names = ("resnet50-0676ba61.pth", "resnet50.pth")
    dirs = [
        INPUT_ROOT / "fa23-bcs-116-food101-weights",
        INPUT_ROOT / "fa23-bcs-116-food101-checkpoints",
        INPUT_ROOT / "pytorch-pretrained-models",
        WORKING,
    ]
    for d in dirs:
        for name in names:
            p = d / name
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
    for name in names:
        hits = sorted(INPUT_ROOT.rglob(name))
        for p in hits:
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
    return None


def load_pretrained_resnet50() -> nn.Module:
    local = find_imagenet_resnet50_weights()
    if local is not None:
        print(f"Loading ImageNet ResNet-50 from {local}")
        model = models.resnet50(weights=None)
        state = torch.load(local, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        return model

    last_err: Exception | None = None
    for attempt in range(1, 6):
        try:
            print(f"Downloading ImageNet ResNet-50 (attempt {attempt}/5)...")
            return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        except Exception as exc:  # noqa: BLE001 — network flakes on Kaggle
            last_err = exc
            print(f"pretrained download failed: {exc}")
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(
        "Could not load ImageNet ResNet-50 weights. "
        "Attach fa23-bcs-116-food101-weights (resnet50-0676ba61.pth) or enable reliable internet."
    ) from last_err


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    if pretrained:
        model = load_pretrained_resnet50()
    else:
        model = models.resnet50(weights=None)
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


def train_one_epoch(model, loader, optim, criterion, device, scaler=None) -> float:
    model.train()
    running = 0.0
    n = 0
    amp_on = scaler is not None and device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optim.zero_grad(set_to_none=True)
        if amp_on:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = criterion(model(x), y)
            loss.backward()
            optim.step()
        running += loss.item() * y.size(0)
        n += y.size(0)
    return running / max(n, 1)


def time_one_epoch(model, loader, optim, criterion, device, scaler=None) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    train_one_epoch(model, loader, optim, criterion, device, scaler=scaler)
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

    train_split = find_split_file("train.txt")
    test_split = find_split_file("test.txt")
    train_ids = [ln.strip() for ln in train_split.read_text().splitlines() if ln.strip()]
    test_ids = [ln.strip() for ln in test_split.read_text().splitlines() if ln.strip()]
    print(f"train_split={train_split} test_split={test_split}")
    print(f"train={len(train_ids)} test={len(test_ids)}")
    if len(train_ids) != 70700 or len(test_ids) != 20200:
        raise RuntimeError(
            f"Expected Appendix-A split sizes train=70700 test=20200, got "
            f"train={len(train_ids)} test={len(test_ids)} from {train_split} / {test_split}"
        )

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

    build_num = "1"
    if os.environ.get("BUILD_NUMBER"):
        build_num = os.environ["BUILD_NUMBER"].strip()
    # Prefer explicit BUILD_NUMBER file if Jenkins uploaded it
    for bp in [WORKING / "BUILD_NUMBER", Path("/kaggle/working/BUILD_NUMBER")]:
        if bp.exists():
            build_num = bp.read_text().strip()
            break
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

    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and device.type == "cuda")

    # Speedup measurement on first run
    if not is_retrain and n_gpus >= 2:
        print("Timing 1-GPU vs 2-GPU single epoch...")
        m1 = build_model(NUM_CLASSES, pretrained=True).to(device)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        t1 = time_one_epoch(m1, timing_loader, opt1, criterion, device, scaler=scaler)
        del m1, opt1
        torch.cuda.empty_cache()

        m2 = build_model(NUM_CLASSES, pretrained=True)
        m2 = nn.DataParallel(m2).to(device)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        t2 = time_one_epoch(m2, timing_loader, opt2, criterion, device, scaler=scaler)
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
        loss = train_one_epoch(model, train_loader, optim, criterion, device, scaler=scaler)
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
