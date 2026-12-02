"""Bonus experiment: a pretrained model (transfer learning) vs. our CNN trained from scratch.

No pretrained model predicts *region* from doodles; pretrained models recognize *objects*.
So we take ResNet-18 trained on ImageNet photos and ask whether its features help with
*who* drew a doodle, not just *what* was drawn:

  linear:   ResNet-18 frozen. Extract its 512 features for every drawing and fit a
            logistic regression on them (the same classifier as our pixel baseline).
  finetune: ResNet-18 fine-tuned end to end on our drawings (all layers, small learning
            rate), with the same training loop as src/train.py.

Both use the same 9 regions, the same test set (12,276 drawings) and the same metrics as
src/evaluate.py, and write results/pretrained.json and results/PRETRAINED.md.

Run:  python -m src.pretrained linear
      python -m src.pretrained finetune
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from .config import RESULTS_DIR, SEED
from .data import load
from .evaluate import cnn_metrics
from .regions import REGIONS
from .train import device, get_accuracy_and_loss, plot_losses

CHECKPOINT = RESULTS_DIR / "resnet18_finetuned.pt"
METHODS = {  # key -> (row name, pretrained on)
    "resnet18_linear": ("ResNet-18 frozen + logistic regression", "ImageNet photos"),
    "resnet18_finetuned": ("ResNet-18 fine-tuned (all layers)", "ImageNet photos"),
}

# ImageNet's per-channel mean and std: the pretrained weights expect inputs normalized this way
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_imagenet(x):
    """(B, 1, 64, 64) pixels 0..255, white ink on black -> what ResNet-18 expects."""
    x = 1 - x.float() / 255.0     # black ink on white paper, like a real drawing
    x = x.repeat(1, 3, 1, 1)      # grayscale -> 3 identical color channels
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


class PretrainedResNet(nn.Module):
    """ResNet-18 with ImageNet weights; the 1000-class ImageNet layer is replaced by 9 regions.

    At 64x64 input, ResNet-18's last feature map is 2x2 (512 channels), averaged to 512 numbers."""

    def __init__(self, n_classes=len(REGIONS)):
        super().__init__()
        self.resnet = resnet18(weights="DEFAULT")  # downloads ~45 MB once
        self.resnet.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.resnet(to_imagenet(x))


def make_loader(images, labels, idx, shuffle=False, batch_size=64):
    """DataLoader that keeps the images as uint8 (4x less memory than float); the
    conversion to float happens per batch, inside the model."""
    x = torch.from_numpy(images[idx]).unsqueeze(1)  # (N, 1, 64, 64) uint8
    y = torch.from_numpy(labels[idx])
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_probs(model, loader):
    """Softmax probabilities of the model for every drawing in the loader (in order)."""
    model.eval()
    return np.concatenate([torch.softmax(model(data.to(device)), 1).cpu().numpy()
                           for data, _ in loader])


def linear():
    """ResNet-18 frozen: ImageNet features + logistic regression."""
    images, meta = load()
    labels = meta["region"]
    model = PretrainedResNet().to(device)
    model.resnet.fc = nn.Identity()  # output the 512 features instead of class scores
    model.eval()

    @torch.no_grad()
    def features(idx):
        loader = make_loader(images, labels, idx, batch_size=512)
        return np.concatenate([model(data.to(device)).cpu().numpy() for data, _ in loader])

    print("Extracting ResNet-18 features ...", flush=True)
    X_train, X_test = features(meta["train"]), features(meta["test"])
    scaler = StandardScaler().fit(X_train)
    print(f"Fitting logistic regression on {len(X_train):,} drawings x 512 features ...", flush=True)
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(scaler.transform(X_train), labels[meta["train"]])
    probs = logreg.predict_proba(scaler.transform(X_test))
    save("resnet18_linear", probs, meta)


def finetune(epochs=15, lr=1e-4):
    """ResNet-18 fine-tuned end to end, same loop as src/train.py (early stopping, patience 3)."""
    torch.manual_seed(SEED)
    images, meta = load()
    labels = meta["region"]
    train_loader = make_loader(images, labels, meta["train"], shuffle=True)
    val_loader = make_loader(images, labels, meta["val"])

    model = PretrainedResNet().to(device)
    criterion = nn.CrossEntropyLoss()
    # lr 10x smaller than for our CNNs: adjust the pretrained weights, don't overwrite them
    optimizer = optim.Adam(model.parameters(), lr=lr)
    print(f"model=resnet18 (ImageNet weights)  lr={lr}  device={device}  "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses, val_accuracies = [], [], []
    best_loss = float("inf")
    wait = 0
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_loss_total = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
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

        if val_loss < best_loss:
            best_loss = val_loss
            wait = 0
            torch.save({"model": model.state_dict()}, CHECKPOINT)
        else:
            wait += 1
        if wait == 3:
            print("Early stopping")
            break

    print("Highest validation accuracy:", round(max(val_accuracies) * 100, 2), "%")
    history = [{"epoch": i + 1, "train_loss": tl, "val_loss": vl, "val_acc": va}
               for i, (tl, vl, va) in enumerate(zip(train_losses, val_losses, val_accuracies))]
    (RESULTS_DIR / "history_resnet18_finetuned.json").write_text(json.dumps(history, indent=2))
    plot_losses(train_losses, val_losses, RESULTS_DIR / "loss_resnet18_finetuned.png")

    # Test set, with the best model (lowest validation loss)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["model"])
    probs = predict_probs(model, make_loader(images, labels, meta["test"], batch_size=512))
    save("resnet18_finetuned", probs, meta)


def save(key, probs, meta):
    """Add one method's test metrics to results/pretrained.json and rewrite PRETRAINED.md."""
    test = meta["test"]
    path = RESULTS_DIR / "pretrained.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results[key] = cnn_metrics(probs, meta["region"][test], meta["object"][test])
    path.write_text(json.dumps(results, indent=2))
    print(f"{METHODS[key][0]}: test accuracy {results[key]['accuracy']:.1%}, "
          f"top-3 {results[key]['top3']:.1%}")
    write_table(results, len(test))


def write_table(results, test_size):
    """PRETRAINED.md: our deep CNN (from metrics.json) next to the pretrained methods."""
    ours = json.loads((RESULTS_DIR / "metrics.json").read_text())
    rows = {"Deep CNN from scratch (ours)": ("none", ours["cnn"]["deep"])}
    rows.update({METHODS[k][0]: (METHODS[k][1], results[k]) for k in METHODS if k in results})
    names = list(rows)
    lines = [
        "# Results (bonus: pretrained models)",
        "",
        f"Region prediction, test set ({test_size:,} drawings, chance = {1 / len(REGIONS):.1%}). "
        "ResNet-18 uses ImageNet weights from torchvision, input 64x64 (grayscale repeated "
        "to 3 channels, ImageNet normalization).",
        "",
        "| Method | Pretrained on | Region accuracy | Top-3 |",
        "|---|---|---|---|",
        f"| Logistic regression on pixels (baseline) | none | {ours['logistic_regression']:.1%} | |",
        *[f"| {n} | {on} | {m['accuracy']:.1%} | {m['top3']:.1%} |" for n, (on, m) in rows.items()],
        "",
        "## Accuracy by true region",
        "",
        "| Region | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
        *[f"| {r} | " + " | ".join(f"{rows[n][1]['per_region'][r]:.1%}" for n in names) + " |"
          for r in REGIONS],
    ]
    (RESULTS_DIR / "PRETRAINED.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["linear", "finetune"])
    args = parser.parse_args()
    linear() if args.method == "linear" else finetune()


if __name__ == "__main__":
    main()
