"""Part 3: one deep CNN per drawing stage, trained only on drawings that are 25, 50 or 75% complete.

Shared code for src/train_f25.py, src/train_f50.py and src/train_f75.py. The question:
is one model trained on mixed drawings as good as a "specialist" model at each stage?

run(fraction) does four steps:
  1. Training images: every drawing at that stage -> data/images_f50.npy (once, ~40 s).
  2. Train the same DeepCNN as the other models with the same loop as src/train.py
     -> results/cnn_deep_f50.pt, history_deep_region_f50.json, loss_deep_region_f50.png
  3. Test it on the test set at 25 / 50 / 75 / 100% complete (data/test_partial.npy).
  4. Rewrite the combined results with every model finished so far
     -> results/fraction_models.json, FRACTION_MODELS.md, train_vs_test_fraction.png

The network and training settings are exactly those of the complete and mixed models, so
the only difference between them is the training images.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import DATA_DIR, RESULTS_DIR, SEED
from .data import get_loaders, load
from .evaluate import cnn_metrics
from .model import DeepCNN
from .partial import FRACTIONS, load_strokes
from .regions import REGIONS
from .render import render
from .train import device, get_accuracy_and_loss, plot_losses

# Every model in the comparison: row name, and the stage it was trained on (None = mixed).
# "complete" and "mixed" were trained earlier (src.train); their results come from partial.json.
ROWS = {
    "f25": ("25% only", 0.25),
    "f50": ("50% only", 0.5),
    "f75": ("75% only", 0.75),
    "complete": ("100% only (complete)", 1.0),
    "mixed": ("mixed 25/50/75/100%", None),
}


def tag(fraction):
    """0.5 -> "f50", used in every file name."""
    return f"f{round(fraction * 100)}"


def render_images(fraction):
    """Step 1: every drawing at this stage, in the same row order as images.npy,
    so the train/val/test split in meta.npz still applies."""
    path = DATA_DIR / f"images_{tag(fraction)}.npy"
    if path.exists():
        print(f"{path.name} already exists", flush=True)
        return
    images, _ = load()
    drawings = load_strokes(images)  # also checks the strokes match images.npy
    tmp = DATA_DIR / f"images_{tag(fraction)}.tmp.npy"  # renamed at the end, so a stopped run never leaves a half-written file
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=images.shape)
    for i, strokes in enumerate(drawings):
        out[i] = render(strokes, fraction=fraction)
    out.flush()
    del out
    os.replace(tmp, path)
    print(f"Saved data/{path.name} ({len(drawings):,} drawings at {fraction:.0%})", flush=True)


def fit(train_loader, val_loader, mean, std, name, checkpoint_path, epochs=15):
    """Step 2: the class training loop (same as src/train.py): Adam + cross-entropy,
    early stopping on the validation loss (patience 3), loss plot."""
    torch.manual_seed(SEED)  # same starting weights every run
    model = DeepCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print(f"model=deep  data={name}  device={device}  "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    train_losses = []
    val_losses = []
    val_accuracies = []
    best_loss = float("inf")
    wait = 0  # epochs in a row without a better validation loss

    for epoch in range(epochs):
        model.train()  # turns dropout on
        train_correct = 0
        train_loss_total = 0

        for data, target in train_loader:
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()              # clear the gradients from the last batch
            output = model(data)               # forward pass: scores for each class
            loss = criterion(output, target)
            loss.backward()                    # backpropagation: compute gradients
            optimizer.step()                   # update the weights

            train_correct += (output.argmax(dim=1) == target).sum().item()
            train_loss_total += loss.item() * len(data)

        train_accuracy = train_correct / len(train_loader.dataset)
        train_loss = train_loss_total / len(train_loader.dataset)
        val_accuracy, val_loss = get_accuracy_and_loss(model, val_loader, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print("Epoch:", epoch + 1)
        print("Training loss:", round(train_loss, 4), " Training accuracy:", round(train_accuracy * 100, 2), "%")
        print("Validation loss:", round(val_loss, 4), " Validation accuracy:", round(val_accuracy * 100, 2), "%",
              flush=True)

        # Save the model whenever validation loss improves; stop after 3 epochs without improvement
        if val_loss < best_loss:
            best_loss = val_loss
            wait = 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std}, checkpoint_path)
        else:
            wait += 1

        if wait == 3:
            print("Early stopping")
            break

    print("Highest validation accuracy:", round(max(val_accuracies) * 100, 2), "%")
    history = [{"epoch": i + 1, "train_loss": tl, "val_loss": vl, "val_acc": va}
               for i, (tl, vl, va) in enumerate(zip(train_losses, val_losses, val_accuracies))]
    (RESULTS_DIR / f"history_deep_region_{name}.json").write_text(json.dumps(history, indent=2))
    plot_losses(train_losses, val_losses, RESULTS_DIR / f"loss_deep_region_{name}.png")


@torch.no_grad()
def test_all_stages(checkpoint_path):
    """Step 3: test metrics of a saved deep CNN on the test set at 25 / 50 / 75 / 100%."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = DeepCNN().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    _, meta = load()
    test = meta["test"]
    y_test, obj_test = meta["region"][test], meta["object"][test]
    test_partial = np.load(DATA_DIR / "test_partial.npy", mmap_mode="r")  # made by src.partial render

    per_stage = []
    for f in range(len(FRACTIONS)):
        x = torch.tensor(test_partial[f], dtype=torch.float32).unsqueeze(1)
        x = (x - checkpoint["mean"]) / checkpoint["std"]  # same normalization as in training
        probs = np.concatenate([torch.softmax(model(batch.to(device)), 1).cpu().numpy()
                                for batch in DataLoader(x, batch_size=512)])
        per_stage.append(cnn_metrics(probs, y_test, obj_test))
    return per_stage


def save(name, per_stage):
    """Step 4: add one model to fraction_models.json and rewrite the table and the grid."""
    path = RESULTS_DIR / "fraction_models.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results[name] = per_stage
    path.write_text(json.dumps(results, indent=2))

    # The complete and mixed models were tested earlier by src.partial evaluate
    earlier = json.loads((RESULTS_DIR / "partial.json").read_text())["deep_cnn"]
    rows = {k: results.get(k) or earlier.get(k) for k in ROWS}
    rows = {k: v for k, v in rows.items() if v}
    write_table(rows)
    plot_grid(rows, RESULTS_DIR / "train_vs_test_fraction.png")


def write_table(rows):
    header = " | ".join(f"{f:.0%}" for f in FRACTIONS)
    lines = [
        "# Results (Part 3: one model per drawing stage)",
        "",
        f"Deep CNN, region test accuracy on drawings 25 / 50 / 75 / 100% complete "
        f"(test set, chance = {1 / len(REGIONS):.1%}, top-3 in brackets). Every model is the same "
        "network with the same training settings; only the training images differ.",
        "",
        "| Trained on | " + header + " |",
        "|---" * (len(FRACTIONS) + 1) + "|",
        *[f"| {ROWS[k][0]} | " + " | ".join(
            (f"**{m['accuracy']:.1%}**" if ROWS[k][1] == frac else f"{m['accuracy']:.1%}") + f" ({m['top3']:.1%})"
            for frac, m in zip(FRACTIONS, per_stage)) + " |"
          for k, per_stage in rows.items()],
        "",
        "Bold = a model tested on the same stage it was trained on. "
        "Grid figure: `train_vs_test_fraction.png`.",
    ]
    (RESULTS_DIR / "FRACTION_MODELS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:-2]))


def plot_grid(rows, path):
    """Rows: what the model was trained on. Columns: what it's tested on. Bold = own stage."""
    acc = np.array([[m["accuracy"] * 100 for m in per_stage] for per_stage in rows.values()])
    chance = 100 / len(REGIONS)
    fig, ax = plt.subplots(figsize=(6.5, 1.2 + 0.55 * len(rows)))
    ax.imshow(acc, cmap="Greys", vmin=chance, vmax=acc.max(), aspect="auto")
    for i, k in enumerate(rows):
        for j, frac in enumerate(FRACTIONS):
            ax.text(j, i, f"{acc[i, j]:.1f}%", ha="center", va="center", fontsize=9,
                    fontweight="bold" if ROWS[k][1] == frac else "normal",
                    color="white" if acc[i, j] > (chance + acc.max()) / 2 else "black")
    ax.set_xticks(range(len(FRACTIONS)), [f"{f:.0%}" for f in FRACTIONS])
    ax.set_yticks(range(len(rows)), [ROWS[k][0] for k in rows])
    ax.set_xlabel("Tested on drawings this complete")
    ax.set_ylabel("Trained on")
    ax.set_title(f"Deep CNN region test accuracy (chance {chance:.1f}%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(fraction):
    """All four steps for the model trained only on drawings `fraction` complete."""
    name = tag(fraction)
    render_images(fraction)
    train_loader, val_loader, _, mean, std = get_loaders("region", images_file=f"images_{name}.npy")
    checkpoint_path = RESULTS_DIR / f"cnn_deep_{name}.pt"
    fit(train_loader, val_loader, mean, std, name, checkpoint_path)
    del train_loader, val_loader  # free the training images before testing
    save(name, test_all_stages(checkpoint_path))
