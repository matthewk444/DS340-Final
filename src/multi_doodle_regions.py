"""Several doodles per person, region by region (deep CNN).

Same simulation as src/multi_doodle.py (k test drawings of k different objects from the
same region, region probabilities multiplied), but split by the person's true region:
  - how often the exact region is guessed, with 1 vs. 6 doodles
  - how often a region on the right continent is guessed (continents from src/continents.py)
  - where the guesses go with 6 doodles (a confusion matrix)
5,000 simulated people per region and number of doodles.

Writes results/MULTI_DOODLE_REGIONS.md, multi_doodle_regions.json,
multi_doodle_by_region.png and multi_doodle_confusion.png.

Run:  python -m src.multi_doodle_regions
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CATEGORIES, RESULTS_DIR, SEED
from .continents import CONTINENT_OF, NAMES, SHARE
from .data import load
from .evaluate import cnn_predict
from .regions import REGIONS

K_VALUES = [1, 6]      # doodles per person
N_PER_REGION = 5000    # simulated people per region and k


def simulate_region(log_p, pools, r, k):
    """The guessed region for N_PER_REGION simulated people from region r with k doodles each."""
    rng = np.random.default_rng(SEED + 100 * r + k)
    guesses = np.empty(N_PER_REGION, dtype=int)
    for i in range(N_PER_REGION):
        objects = rng.choice(len(CATEGORIES), size=k, replace=False)          # k different objects
        picks = [rng.choice(pools[r, o]) for o in objects]                    # one drawing of each
        guesses[i] = log_p[picks].sum(axis=0).argmax()                        # multiply the probabilities
    return guesses


def plot_by_region(confusion, path):
    """Exact-region accuracy per true region, 1 vs. 6 doodles."""
    x = np.arange(len(REGIONS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, k in enumerate(K_VALUES):
        acc = np.diag(confusion[k]) * 100
        bars = ax.bar(x + (i - 0.5) * width, acc, width, label=f"{k} doodle{'s' if k > 1 else ''}")
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    ax.axhline(100 / len(REGIONS), color="gray", linestyle="--", label=f"Chance ({100 / len(REGIONS):.1f}%)")
    ax.set_xticks(x, REGIONS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Exact region guessed (%)")
    ax.set_title("Deep CNN: accuracy by the person's true region (simulated people)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def by_continent(cm):
    """For each true continent: share of its people guessed on the right continent (any of its
    regions). Every region has the same number of people, so we average over its regions."""
    return np.array([np.mean([cm[r][CONTINENT_OF == c].sum() for r in np.flatnonzero(CONTINENT_OF == c)])
                     for c in range(len(NAMES))])


def plot_by_continent(confusion, path):
    """Right continent guessed per true continent, 1 vs. 6 doodles, with each continent's starting point."""
    x = np.arange(len(NAMES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, k in enumerate(K_VALUES):
        bars = ax.bar(x + (i - 0.5) * width, by_continent(confusion[k]) * 100, width,
                      label=f"{k} doodle{'s' if k > 1 else ''}")
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    # The starting point differs per continent: Asia is 3 of the 9 regions (33%), Europe 2 (22%), ...
    ax.hlines(SHARE * 100, x - width, x + width, colors="gray", linestyles="--",
              label="Starting point (share of the data)")
    ax.set_xticks(x, NAMES, fontsize=8)
    ax.set_ylabel("Right continent guessed (%)")
    ax.set_title("Deep CNN: right continent by the person's true continent (simulated people)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, k, path):
    """Where the guesses go: rows = true region, columns = guessed region, % of each row."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max())
    for i in range(len(REGIONS)):
        for j in range(len(REGIONS)):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(REGIONS)), REGIONS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(REGIONS)), REGIONS, fontsize=8)
    ax.set_xlabel("Guessed region")
    ax.set_ylabel("True region")
    ax.set_title(f"Deep CNN, {k} doodles per person: where the guesses go (% of each row)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_table(confusion, path):
    first, last = K_VALUES
    same_continent = CONTINENT_OF[:, None] == CONTINENT_OF[None, :]  # region pairs on the same continent
    rows = []
    for r, name in enumerate(REGIONS):
        right_cont = [confusion[k][r][same_continent[r]].sum() for k in K_VALUES]
        wrong = [(confusion[last][r, j], REGIONS[j]) for j in range(len(REGIONS)) if j != r]
        p, top_wrong = max(wrong)
        rows.append(f"| {name} | {confusion[first][r, r]:.1%} | **{confusion[last][r, r]:.1%}** | "
                    f"{NAMES[CONTINENT_OF[r]]}: {right_cont[0]:.0%} → {right_cont[1]:.0%} | {top_wrong} ({p:.0%}) |")
    lines = [
        "# Results: several doodles per person, by region (deep CNN)",
        "",
        f"Simulated people ({N_PER_REGION:,} per region and row): test drawings of different objects "
        "from the same region, by different people; region probabilities multiplied. "
        f"Chance = {1 / len(REGIONS):.1%} for the exact region.",
        "",
        f"| True region | {first} doodle | {last} doodles | Right continent ({first} → {last} doodles) | "
        f"Most common wrong guess ({last} doodles) |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "## By continent",
        "",
        "Share of each continent's people guessed on the right continent (any of its regions), "
        "next to the starting point (the continent's share of the data).",
        "",
        f"| True continent | Starting point | {first} doodle | {last} doodles |",
        "|---|---|---|---|",
        *[f"| {c} | {SHARE[j]:.0%} | {by_continent(confusion[first])[j]:.0%} | "
          f"**{by_continent(confusion[last])[j]:.0%}** |" for j, c in enumerate(NAMES)],
        "",
        "Charts: `multi_doodle_by_region.png` (accuracy per region), "
        "`multi_doodle_by_continent.png` (right continent per continent), "
        f"`multi_doodle_confusion.png` (where the guesses go with {last} doodles).",
    ]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:-2]))


def main():
    images, meta = load()
    test = meta["test"]
    region, obj = meta["region"][test], meta["object"][test]
    log_p = np.log(cnn_predict("deep", images, meta["region"], test) + 1e-9)
    pools = {(r, o): np.flatnonzero((region == r) & (obj == o))
             for r in range(len(REGIONS)) for o in range(len(CATEGORIES))}

    # confusion[k][true region, guessed region] = share of that region's people
    confusion = {}
    for k in K_VALUES:
        confusion[k] = np.array([np.bincount(simulate_region(log_p, pools, r, k), minlength=len(REGIONS))
                                 for r in range(len(REGIONS))]) / N_PER_REGION

    (RESULTS_DIR / "multi_doodle_regions.json").write_text(json.dumps(
        {"people_per_region": N_PER_REGION, "regions": REGIONS,
         "confusion": {str(k): confusion[k].round(4).tolist() for k in K_VALUES}}, indent=2))
    write_table(confusion, RESULTS_DIR / "MULTI_DOODLE_REGIONS.md")
    plot_by_region(confusion, RESULTS_DIR / "multi_doodle_by_region.png")
    plot_by_continent(confusion, RESULTS_DIR / "multi_doodle_by_continent.png")
    plot_confusion(confusion[K_VALUES[-1]], K_VALUES[-1], RESULTS_DIR / "multi_doodle_confusion.png")


if __name__ == "__main__":
    main()
