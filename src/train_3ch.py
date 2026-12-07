"""Deep CNN on 3-channel images: ink + drawing order + stroke direction (src/render.py, render3).

Same network and training settings as the other deep CNNs (Adam lr 0.001, cross-entropy,
early stopping on the validation loss with patience 3); only the input differs:
3 channels instead of 1, so the CNN can see habits like which way someone draws a circle.

Steps:
  1. Render every drawing with render3 -> data/images3.npy, shape (N, 3, 64, 64), same rows
     as images.npy so the train/val/test split in meta.npz still applies (once, ~2 min).
  2. Train -> results/cnn_deep_3ch.pt, history_deep_region_3ch.json, loss_deep_region_3ch.png
Then run src.evaluate_3ch for the comparison with the 1-channel model.

Run:  python -m src.train_3ch
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from .config import DATA_DIR, RESULTS_DIR, SEED
from .data import load
from .model import DeepCNN
from .partial import load_strokes
from .render import render3
from .train import device, get_accuracy_and_loss, plot_losses

IMAGES_FILE = DATA_DIR / "images3.npy"
CHECKPOINT = RESULTS_DIR / "cnn_deep_3ch.pt"


def render_images():
    """Step 1: every drawing as a 3-channel image, in the same row order as images.npy."""
    if IMAGES_FILE.exists():
        print(f"{IMAGES_FILE.name} already exists", flush=True)
        return
    images, _ = load()
    drawings = load_strokes(images)  # also checks the strokes match images.npy
    tmp = DATA_DIR / "images3.tmp.npy"  # renamed at the end, so a stopped run never leaves a half-written file
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(images), 3, *images.shape[1:]))
    for i, strokes in enumerate(drawings):
        out[i] = render3(strokes)
        if (i + 1) % 20000 == 0:
            print(f"rendered {i + 1}/{len(drawings)}", flush=True)
    out.flush()
    del out
    os.replace(tmp, IMAGES_FILE)
    print(f"Saved data/{IMAGES_FILE.name}", flush=True)


class Images3(Dataset):
    """3-channel images kept as uint8 (a float copy of the training set would need ~5 GB of RAM);
    each image is turned into floats and normalized only when the DataLoader asks for it."""

    def __init__(self, images, labels, mean, std):
        self.x = torch.from_numpy(images)            # (N, 3, 64, 64) uint8
        self.y = torch.from_numpy(labels).long()
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.x[i].float() - self.mean) / self.std, self.y[i]


def channel_stats(x):
    """Mean and std of each channel over the training images (in chunks, to save memory)."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    for start in range(0, len(x), 4096):
        chunk = x[start:start + 4096].astype(np.float64)
        total += chunk.sum(axis=(0, 2, 3))
        total_sq += (chunk ** 2).sum(axis=(0, 2, 3))
    n = len(x) * x.shape[2] * x.shape[3]
    mean = total / n
    return mean.tolist(), np.sqrt(total_sq / n - mean ** 2).tolist()


def get_loaders(batch_size=64):
    """Train / val DataLoaders, normalized per channel with the training mean and std."""
    images = np.load(IMAGES_FILE, mmap_mode="r")
    meta = dict(np.load(DATA_DIR / "meta.npz"))
    X_train, X_val = images[meta["train"]], images[meta["val"]]
    mean, std = channel_stats(X_train)  # training data only, so nothing leaks from val/test
    train_loader = DataLoader(Images3(X_train, meta["region"][meta["train"]], mean, std),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Images3(X_val, meta["region"][meta["val"]], mean, std),
                            batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, mean, std


def main(epochs=15):
    render_images()
    torch.manual_seed(SEED)  # same starting weights every run
    train_loader, val_loader, mean, std = get_loaders()

    model = DeepCNN(in_channels=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    print(f"model=deep  input=3 channels  device={device}  "
          f"params={sum(p.numel() for p in model.parameters()):,}  channel mean={np.round(mean, 2)}")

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
            # the per-channel mean and std are saved too, so new drawings are normalized the same way
            torch.save({"model": model.state_dict(), "mean": mean, "std": std}, CHECKPOINT)
        else:
            wait += 1

        if wait == 3:
            print("Early stopping")
            break

    print("Highest validation accuracy:", round(max(val_accuracies) * 100, 2), "%")
    history = [{"epoch": i + 1, "train_loss": tl, "val_loss": vl, "val_acc": va}
               for i, (tl, vl, va) in enumerate(zip(train_losses, val_losses, val_accuracies))]
    (RESULTS_DIR / "history_deep_region_3ch.json").write_text(json.dumps(history, indent=2))
    plot_losses(train_losses, val_losses, RESULTS_DIR / "loss_deep_region_3ch.png")


if __name__ == "__main__":
    main()
