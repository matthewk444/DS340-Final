"""Drawing game server.

Serves the page, predicts the region (and what is drawn) from the strokes on the
canvas, and gives the page the region and continent names. The page combines a
round of drawings and adds region probabilities up into continents.

Run (from the repo root):  .venv/bin/python -m uvicorn app.server:app --port 8340
"""
import json
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.config import CATEGORIES, RESULTS_DIR, model_path
from src.continents import CONTINENTS, NAMES, SHARE
from src.model import MODELS
from src.regions import REGIONS
from src.render import normalize, render

MODEL_NAME = "deep"  # region model shown on the page


def load_model(name, target, n_classes):
    """Returns the model and the (mean, std) it was trained with."""
    checkpoint = torch.load(model_path(name, target), map_location="cpu")
    m = MODELS[name](n_classes)
    m.load_state_dict(checkpoint["model"])
    return m.eval(), (checkpoint["mean"], checkpoint["std"])


region_model, region_norm = load_model(MODEL_NAME, "region", len(REGIONS))       # where the drawer is from
object_model, object_norm = load_model("small", "object", len(CATEGORIES))       # what is drawn

app = FastAPI()
HERE = Path(__file__).parent


class Drawing(BaseModel):
    strokes: list[list[list[float]]]  # [[xs, ys], ...] in canvas pixels


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/map.svg")
def world_map():
    """Continent map for the page (built once by app/make_map.py)."""
    return FileResponse(HERE / "map.svg", media_type="image/svg+xml")


@app.get("/metrics")
def metrics():
    """Names for the page (regions, continents, objects) plus the test-set results."""
    full = json.loads((RESULTS_DIR / "metrics.json").read_text())
    return {
        "model": MODEL_NAME,
        "regions": REGIONS,
        "test_size": full["test_size"],
        "chance": full["chance"],
        "majority_class": full["majority_class"],
        "logistic_regression": full["logistic_regression"],
        "cnn": {n: {k: v[k] for k in ("accuracy", "top3", "per_region")}
                for n, v in full["cnn"].items()},
        "object_accuracy": full.get("object_cnn", {}).get("accuracy"),
        # continent -> its regions, and each continent's share of the data (the starting point)
        "continents": CONTINENTS,
        "share": dict(zip(NAMES, SHARE.tolist())),
        "objects": CATEGORIES,
    }


@app.post("/predict")
def predict(d: Drawing):
    strokes = [s for s in d.strokes if len(s) == 2 and len(s[0]) > 0]
    if not strokes:
        raise HTTPException(400, "empty drawing")
    # Same preprocessing as the training data: Quick, Draw! normalization, then a 64x64 image
    img = render(normalize(strokes))
    x = torch.from_numpy(img).float().view(1, 1, *img.shape)
    with torch.no_grad():
        mean, std = region_norm
        region_probs = torch.softmax(region_model((x - mean) / std), 1)[0].tolist()
        mean, std = object_norm
        object_probs = torch.softmax(object_model((x - mean) / std), 1)[0].tolist()
    return {"regions": REGIONS, "probs": region_probs,
            "objects": CATEGORIES, "object_probs": object_probs}
