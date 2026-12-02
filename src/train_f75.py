"""Deep CNN trained only on drawings that are 75% complete (proposal Part 3).

Same network and training settings as the other deep CNNs; see src/fraction_models.py.
Saves results/cnn_deep_f75.pt and adds its row to results/FRACTION_MODELS.md.

Run:  python -m src.train_f75
"""
from .fraction_models import run

if __name__ == "__main__":
    run(0.75)
