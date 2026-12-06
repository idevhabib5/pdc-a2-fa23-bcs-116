"""Food-101 prediction service for CSC334 Assignment 2."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

APP_DIR = Path(__file__).resolve().parent
METRICS_PATH = APP_DIR / "metrics.json"
MODEL_PATH = APP_DIR / "model.pt"
CLASSES_PATH = APP_DIR / "classes.txt"

# Food-101 class order (alphabetical), used if classes.txt is missing.
DEFAULT_CLASSES = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheese_plate", "cheesecake", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder",
    "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes",
    "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice",
    "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich",
    "grilled_salmon", "guacamole", "gyoza", "hamburger", "hot_and_sour_soup",
    "hot_dog", "huevos_rancheros", "hummus", "ice_cream", "lasagna",
    "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons",
    "miso_soup", "mussels", "nachos", "omelette", "onion_rings", "oysters",
    "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck", "pho",
    "pizza", "pork_chop", "poutine", "prime_rib", "pulled_pork_sandwich", "ramen",
    "ravioli", "red_velvet_cake", "risotto", "samosa", "sashimi", "scallops",
    "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese", "spaghetti_carbonara",
    "spring_rolls", "steak", "strawberry_shortcake", "sushi", "tacos", "takoyaki",
    "tiramisu", "tuna_tartare", "waffles",
]

TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

app = FastAPI(title="Food-101 Classifier", version="1.0.0")
_state: dict = {"model": None, "classes": DEFAULT_CLASSES, "device": torch.device("cpu")}


def load_classes() -> list[str]:
    if CLASSES_PATH.exists():
        classes = [ln.strip() for ln in CLASSES_PATH.read_text().splitlines() if ln.strip()]
        if len(classes) == 101:
            return classes
    return list(DEFAULT_CLASSES)


def build_model(num_classes: int = 101) -> nn.Module:
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model() -> nn.Module:
    classes = load_classes()
    model = build_model(len(classes))
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model weights at {MODEL_PATH}")
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Strip DataParallel prefix if present.
    cleaned = {}
    for k, v in state.items():
        cleaned[k[7:] if k.startswith("module.") else k] = v
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


@app.on_event("startup")
def startup() -> None:
    _state["classes"] = load_classes()
    if MODEL_PATH.exists():
        _state["model"] = load_model()
    else:
        _state["model"] = None


@app.get("/accuracy")
def accuracy():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=500, detail="metrics.json missing")
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    try:
        raw = await image.read()
        from io import BytesIO

        img = Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"invalid image: {exc}") from exc

    tensor = TRANSFORM(img).unsqueeze(0)
    with torch.no_grad():
        logits = _state["model"](tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    label = _state["classes"][int(idx)]
    return {"label": label, "confidence": float(conf)}
