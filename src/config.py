"""Shared settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def model_path(name, target="region", data="complete"):
    """Checkpoint path. Region models: cnn_<name>.pt, object models: cnn_<name>_object.pt.
    Models trained on mixed partial + complete drawings get a _mixed suffix."""
    stem = f"cnn_{name}" if target == "region" else f"cnn_{name}_{target}"
    return RESULTS_DIR / (stem + ("_mixed" if data == "mixed" else "") + ".pt")


# Objects whose drawing style plausibly differs between countries.
CATEGORIES = [
    "house", "power outlet", "bread", "mailbox", "bus",
    "car", "tree", "cup", "chair", "face",
    "snowman", "sun", "hat", "bicycle", "teapot",
]

PER_REGION = 2000   # drawings kept per (object, region)
IMG_SIZE = 64
SEED = 340
