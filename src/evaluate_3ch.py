"""Does seeing *how* a doodle was drawn help? 1-channel vs. 3-channel deep CNN.

Both are the same DeepCNN with the same training settings. The 1-channel model
(results/cnn_deep.pt) sees only the ink; the 3-channel model (results/cnn_deep_3ch.pt,
made by src.train_3ch) also sees the drawing order and the stroke direction (render3).

Compares, on the same 12,276 test drawings:
  1. one doodle: accuracy, top-3, per region, per object
  2. several doodles per person (1 to 6), simulated the same way as src.multi_doodle
     (same simulated people for both models): exact region and top-3   -> main plot
  3. right continent with 1 and 6 doodles (as in src.continents)
  4. unfinished drawings (25 / 50 / 75 / 100%), as in src.partial
And, without any model: which way people draw a closed circle (face outline, cup rim),
by region, straight from the strokes, to see whether the habit differs at all.

Writes results/THREE_CHANNEL.md, three_channel.json, three_channel.png (accuracy vs.
number of doodles) and three_channel_samples.png (what the three channels look like).

Run:  python -m src.evaluate_3ch      (after python -m src.train_3ch)
"""
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CATEGORIES, DATA_DIR, RESULTS_DIR
from .continents import SHARE, simulate_people, summarize
from .data import load
from .evaluate import cnn_metrics, cnn_predict
from .model import DeepCNN
from .multi_doodle import simulate
from .partial import FRACTIONS, load_strokes
from .regions import REGIONS
from .render import render3
from .train import device
from .train_3ch import CHECKPOINT, IMAGES_FILE

DOODLES = range(1, 7)          # 1 to 6 doodles per person, like a round of the game
CHANCE = 1 / len(REGIONS)      # exact region
CHANCE_TOP3 = 3 / len(REGIONS)  # true region among 3 guesses
BLUE, ORANGE = "#257de0", "#f47230"  # 1-channel, 3-channel (checked for colorblind readers)


@torch.no_grad()
def predict3(images3):
    """Region probabilities of the 3-channel model for an array of (3, 64, 64) uint8 images."""
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    model = DeepCNN(in_channels=3).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    mean = torch.tensor(checkpoint["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(checkpoint["std"]).view(1, 3, 1, 1)
    probs = []
    for start in range(0, len(images3), 512):
        x = (torch.from_numpy(np.asarray(images3[start:start + 512])).float() - mean) / std
        probs.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(probs)


def circle_direction():
    """Share of closed, large first strokes drawn clockwise (on screen), per region.

    Face outlines and cup rims are usually the first stroke. A stroke counts if it is
    big (at least 40% of the box) and closed (ends within 20% of its size from its start).
    Its direction is the sign of its area (shoelace formula; y points down on screen)."""
    rows = []
    for word in ("face", "cup"):
        with gzip.open(DATA_DIR / f"{word}.json.gz", "rt") as f:
            for d in json.load(f)["drawings"]:
                xs, ys = (np.asarray(v, float) for v in d["strokes"][0])
                size = max(np.ptp(xs), np.ptp(ys)) if len(xs) >= 8 else 0
                if size < 0.4 * 255 or np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) > 0.2 * size:
                    continue
                area = np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys)
                rows.append((word, d["region"], area > 0))
    word, region, clockwise = (np.array(c) for c in zip(*rows))
    return {w: {r: {"n": int(((word == w) & (region == i)).sum()),
                    "clockwise": float(clockwise[(word == w) & (region == i)].mean())}
                for i, r in enumerate(REGIONS)} for w in ("face", "cup")}


def plot_doodles(multi, path):
    """Accuracy vs. number of doodles: both models, exact region (solid) and top-3 (dashed)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ks = list(DOODLES)
    for name, color in (("1 channel (ink)", BLUE), ("3 channels (ink + order + direction)", ORANGE)):
        for key, style, marker, label in (("accuracy", "-", "o", "exact region"), ("top3", "--", "s", "top 3")):
            y = [row[key] * 100 for row in multi[name]]
            ax.plot(ks, y, style, color=color, marker=marker, markersize=6, linewidth=2,
                    label=f"{name}, {label}")
            ax.annotate(f"{y[-1]:.0f}%", (ks[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#333333")
    for level, text in ((CHANCE, "chance, exact"), (CHANCE_TOP3, "chance, top 3")):
        ax.axhline(level * 100, color="#999999", linestyle=":", linewidth=1)
        ax.text(1, level * 100 + 1, f"{text} ({level:.1%})", fontsize=7, color="#666666")
    ax.set_xticks(ks)
    ax.set_xlim(0.8, ks[-1] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Doodles per person (each of a different object)")
    ax.set_ylabel("Right region (%)")
    ax.set_title("Deep CNN, 1 vs. 3 input channels (simulated people, test set)", fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_samples(path):
    """The three channels for a real face and for a circle drawn both ways."""
    with gzip.open(DATA_DIR / "face.json.gz", "rt") as f:
        face = json.load(f)["drawings"][0]["strokes"]
    a = np.linspace(0, 2 * np.pi, 40)
    clockwise = [[list(128 + 100 * np.cos(a)), list(128 + 100 * np.sin(a))]]
    counter = [[clockwise[0][0][::-1], clockwise[0][1][::-1]]]
    examples = [("face (dataset)", face), ("circle, clockwise", clockwise), ("circle, counterclockwise", counter)]
    fig, axes = plt.subplots(3, 3, figsize=(6, 6.3))
    for row, (name, strokes) in enumerate(examples):
        img = render3(strokes)
        for c, channel in enumerate(["ink", "drawing order", "stroke direction"]):
            axes[row, c].imshow(img[c], cmap="gray", vmin=0, vmax=255)
            axes[row, c].set_xticks([]); axes[row, c].set_yticks([])
            if row == 0:
                axes[row, c].set_title(channel, fontsize=9)
        axes[row, 0].set_ylabel(name, fontsize=8)
    fig.suptitle("What the 3-channel CNN sees (dim = early, bright = late)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_table(one, multi, cont, partial, circles, path):
    m1, m3 = one["1 channel"], one["3 channels"]
    names = list(multi)
    lines = [
        "# Results: 1-channel vs. 3-channel deep CNN",
        "",
        "Same network and training settings; the 3-channel model also sees the drawing order "
        "(early ink dim, late ink bright) and the stroke direction (each stroke dim to bright). "
        f"Test set: {one['test_size']:,} drawings. Chance: {CHANCE:.1%} exact, {CHANCE_TOP3:.1%} top 3.",
        "",
        "## One doodle",
        "",
        "| Model | Accuracy | Top-3 |",
        "|---|---|---|",
        f"| 1 channel (ink) | {m1['accuracy']:.1%} | {m1['top3']:.1%} |",
        f"| 3 channels (ink + order + direction) | **{m3['accuracy']:.1%}** | **{m3['top3']:.1%}** |",
        "",
        "Standard error of one accuracy here is about ±0.3 pt.",
        "",
        "| Region | 1 channel | 3 channels |",
        "|---|---|---|",
        *[f"| {r} | {m1['per_region'][r]:.1%} | {m3['per_region'][r]:.1%} |" for r in REGIONS],
        "",
        "| Object | 1 channel | 3 channels |",
        "|---|---|---|",
        *[f"| {c} | {m1['per_object'][c]:.1%} | {m3['per_object'][c]:.1%} |" for c in CATEGORIES],
        "",
        "## Several doodles per person",
        "",
        "Simulated people (20,000 per row, the same people for both models): test drawings of "
        "different objects from the same region, by different people; region probabilities multiplied.",
        "",
        "| Doodles | " + " | ".join(f"{n}: exact | top 3" for n in names) + " |",
        "|---" * (1 + 2 * len(names)) + "|",
        *[f"| {k} | " + " | ".join(f"{multi[n][i]['accuracy']:.1%} | {multi[n][i]['top3']:.1%}" for n in names) + " |"
          for i, k in enumerate(DOODLES)],
        "",
        "Chart: `three_channel.png`.",
        "",
        "## Right continent (what the game shows)",
        "",
        f"Starting point: always guessing Asia is right {SHARE.max():.1%} of the time.",
        "",
        "| Model | 1 doodle | 6 doodles |",
        "|---|---|---|",
        *[f"| {n} | {cont[n]['1']:.1%} | {cont[n]['6']:.1%} |" for n in cont],
        "",
        "## Unfinished drawings",
        "",
        "First 25 / 50 / 75 / 100% of the points, as in `PARTIAL.md`. Both models were trained on complete drawings.",
        "",
        "| Model | " + " | ".join(f"{f:.0%}" for f in FRACTIONS) + " |",
        "|---" * (len(FRACTIONS) + 1) + "|",
        *[f"| {n} | " + " | ".join(f"{m['accuracy']:.1%}" for m in partial[n]) + " |" for n in partial],
        "",
        "## Which way people draw circles (no model)",
        "",
        "First stroke of face and cup drawings, when it is a large closed loop; share drawn clockwise "
        "(on screen). All drawings in data/, all splits.",
        "",
        "| Region | Face: clockwise | Face: n | Cup: clockwise | Cup: n |",
        "|---|---|---|---|---|",
        *[f"| {r} | {circles['face'][r]['clockwise']:.0%} | {circles['face'][r]['n']:,} | "
          f"{circles['cup'][r]['clockwise']:.0%} | {circles['cup'][r]['n']:,} |" for r in REGIONS],
        "",
        "Samples of the three channels: `three_channel_samples.png`.",
    ]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    images, meta = load()
    labels, test = meta["region"], meta["test"]
    y_test, obj_test = labels[test], meta["object"][test]
    images3 = np.load(IMAGES_FILE, mmap_mode="r")

    probs = {"1 channel": cnn_predict("deep", images, labels, test),
             "3 channels": predict3(images3[test])}
    one = {n: cnn_metrics(p, y_test, obj_test) for n, p in probs.items()}
    one["test_size"] = len(test)

    names = {"1 channel": "1 channel (ink)", "3 channels": "3 channels (ink + order + direction)"}
    multi = {names[n]: [dict(zip(("accuracy", "top3"), simulate(p, y_test, obj_test, k))) for k in DOODLES]
             for n, p in probs.items()}
    cont = {names[n]: {str(k): summarize(*simulate_people(p, y_test, obj_test, k))["accuracy"] for k in (1, 6)}
            for n, p in probs.items()}

    # Unfinished test drawings, rendered in memory (the 1-channel results come from src.partial)
    drawings = load_strokes(images)
    partial = {names["1 channel"]: json.loads((RESULTS_DIR / "partial.json").read_text())["deep_cnn"]["complete"],
               names["3 channels"]: []}
    for frac in FRACTIONS:
        x = images3[test] if frac == 1 else np.stack([render3(drawings[i], fraction=frac) for i in test])
        partial[names["3 channels"]].append(cnn_metrics(predict3(x), y_test, obj_test))
    del drawings

    circles = circle_direction()
    (RESULTS_DIR / "three_channel.json").write_text(json.dumps(
        {"one_doodle": {n: {k: one[n][k] for k in ("accuracy", "top3", "per_region", "per_object")}
                        for n in probs},
         "multi_doodle": multi, "continent": cont,
         "partial": {n: [m["accuracy"] for m in v] for n, v in partial.items()},
         "circle_direction": circles}, indent=2))
    write_table(one, multi, cont, partial, circles, RESULTS_DIR / "THREE_CHANNEL.md")
    plot_doodles(multi, RESULTS_DIR / "three_channel.png")
    plot_samples(RESULTS_DIR / "three_channel_samples.png")


if __name__ == "__main__":
    main()
