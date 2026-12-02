"""Part 3: how well does the region CNN do on drawings that aren't finished yet?

A partial drawing is the first 25 / 50 / 75 / 100% of its points in drawing order,
re-scaled to fill the box (the same thing the app does while someone is drawing).

  render:   recover every drawing's strokes and render
              data/test_partial.npy  - the test set at each fraction, shape (4, N_test, 64, 64)
              data/images_mixed.npy  - every drawing at one random fraction (for --data mixed)
            plus results/partial_samples.png (a few drawings at each fraction)
  evaluate: test accuracy of the deep CNN trained on complete drawings and, if it has
            been trained, the one trained on mixed drawings, at each fraction
              results/partial.json, results/PARTIAL.md, results/accuracy_vs_completeness.png

Run:  python -m src.partial render
      python -m src.partial evaluate
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DATA_DIR, IMG_SIZE, RESULTS_DIR, SEED, model_path
from .data import load
from .evaluate import cnn_metrics, cnn_predict
from .prepare import select
from .regions import REGIONS
from .render import render

FRACTIONS = [0.25, 0.5, 0.75, 1.0]
LABELS = {"complete": "Trained on complete drawings",
          "mixed": "Trained on mixed partial + complete drawings"}


def load_strokes(images):
    """The strokes of every drawing, in the same order as images.npy.

    prepare.py picked the drawings with a fixed seed, so picking again gives the same
    drawings. We check that on 200 random rows before trusting it."""
    drawings, _, _ = select(np.random.default_rng(SEED))
    check = np.random.default_rng(0).choice(len(drawings), 200, replace=False)
    bad = [i for i in check if not (render(drawings[i]) == images[i]).all()]
    if len(drawings) != len(images) or bad:
        raise SystemExit("strokes don't match data/images.npy; re-run python -m src.prepare")
    print(f"Strokes match images.npy (checked {len(check)} drawings)", flush=True)
    return drawings


def render_partial():
    images, meta = load()
    drawings = load_strokes(images)
    test = meta["test"]

    # 1) The test set at every fraction
    out = np.lib.format.open_memmap(DATA_DIR / "test_partial.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(FRACTIONS), len(test), IMG_SIZE, IMG_SIZE))
    for f, frac in enumerate(FRACTIONS):
        for j, i in enumerate(test):
            out[f, j] = render(drawings[i], fraction=frac)
        print(f"test set at {frac:.0%} done", flush=True)
    out.flush()

    # 2) Every drawing at one random fraction. Same rows as images.npy, so the train/val
    #    indices in meta.npz still apply; train.py --data mixed uses the train/val rows.
    rng = np.random.default_rng(SEED)
    fraction = rng.choice(FRACTIONS, len(drawings))
    mixed = np.lib.format.open_memmap(DATA_DIR / "images_mixed.npy", mode="w+",
                                      dtype=np.uint8, shape=images.shape)
    for i, strokes in enumerate(drawings):
        mixed[i] = render(strokes, fraction=fraction[i])
        if (i + 1) % 20000 == 0:
            print(f"mixed: rendered {i + 1}/{len(drawings)}", flush=True)
    mixed.flush()
    np.save(DATA_DIR / "mixed_fraction.npy", fraction)

    # A few test drawings at each fraction, to check by eye
    picks = np.random.default_rng(1).choice(len(test), 6, replace=False)
    fig, axes = plt.subplots(len(picks), len(FRACTIONS), figsize=(len(FRACTIONS) * 1.3, len(picks) * 1.3))
    for r, j in enumerate(picks):
        for f, frac in enumerate(FRACTIONS):
            ax = axes[r, f]
            ax.imshow(255 - out[f, j], cmap="gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{frac:.0%}", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "partial_samples.png", dpi=120)
    print("Saved data/test_partial.npy, data/images_mixed.npy, results/partial_samples.png")


def plot(results, path):
    """Accuracy vs. % complete, one line per training method, plus chance."""
    x = [int(f * 100) for f in FRACTIONS]
    plt.figure()
    for data, per_fraction in results.items():
        plt.plot(x, [m["accuracy"] * 100 for m in per_fraction], marker="o", label=LABELS[data])
    plt.axhline(100 / len(REGIONS), color="gray", linestyle="--",
                label=f"Chance ({100 / len(REGIONS):.1f}%)")
    plt.xticks(x, [f"{v}%" for v in x])
    plt.xlabel("Drawing complete")
    plt.ylabel("Region test accuracy (%)")
    plt.title("Deep CNN on partial drawings (test set)")
    top = max(m["accuracy"] * 100 for per_fraction in results.values() for m in per_fraction)
    plt.ylim(10, top + 2.5)  # leaves room for the legend above the lines
    plt.legend(loc="upper left")
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate_partial():
    _, meta = load()
    test = meta["test"]
    y_test, obj_test = meta["region"][test], meta["object"][test]
    test_partial = np.load(DATA_DIR / "test_partial.npy", mmap_mode="r")
    idx = np.arange(len(test))

    results = {}
    for data in ["complete", "mixed"]:  # the mixed model is skipped until it has been trained
        if not model_path("deep", "region", data).exists():
            continue
        results[data] = [cnn_metrics(cnn_predict("deep", test_partial[f], y_test, idx, data=data),
                                     y_test, obj_test)
                         for f in range(len(FRACTIONS))]

    (RESULTS_DIR / "partial.json").write_text(json.dumps(
        {"fractions": FRACTIONS, "test_size": int(len(test)), "chance": 1 / len(REGIONS),
         "deep_cnn": results}, indent=2))
    plot(results, RESULTS_DIR / "accuracy_vs_completeness.png")

    header = " | ".join(f"{f:.0%}" for f in FRACTIONS)
    lines = [
        "# Results (Part 3: partial drawings)",
        "",
        f"Deep CNN, test set ({len(test):,} drawings, chance = {1 / len(REGIONS):.1%}). "
        "A partial drawing is the first X% of its points, re-scaled to fill the box.",
        "",
        "## Region accuracy (top-3 in brackets)",
        "",
        "| Trained on | " + header + " |",
        "|---" * (len(FRACTIONS) + 1) + "|",
        *[f"| {data} | " + " | ".join(f"{m['accuracy']:.1%} ({m['top3']:.1%})" for m in per_fraction) + " |"
          for data, per_fraction in results.items()],
        "",
        "Chart: `accuracy_vs_completeness.png`. Example partial drawings: `partial_samples.png`.",
    ]
    (RESULTS_DIR / "PARTIAL.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:-2]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["render", "evaluate"])
    args = parser.parse_args()
    render_partial() if args.step == "render" else evaluate_partial()


if __name__ == "__main__":
    main()
