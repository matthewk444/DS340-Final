"""Continent confidence: "the model is x% sure this person is from Asia".

Our 9 regions don't overlap, so a continent's probability is the sum of its regions'
probabilities, e.g. P(Asia) = P(South Asia) + P(East Asia) + P(Southeast Asia).

We simulate people the same way as src/multi_doodle.py (k test drawings of k different
objects from the same region, region probabilities multiplied), then add up continents:
  - continent accuracy for 1 to 10 doodles, vs. the share of the data (always guessing
    Asia is right 33.3% of the time, because Asia is 3 of our 9 equal regions)
  - how confident the model is in each person's true continent
  - calibration: when the model says "70% Asia", is the person Asian about 70% of the time?

Writes results/CONTINENTS.md, continents.json, continent_accuracy.png, continent_calibration.png.

Run:  python -m src.continents
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CATEGORIES, RESULTS_DIR, SEED
from .multi_doodle import test_probs
from .regions import REGIONS

CONTINENTS = {
    "Asia": ["South Asia", "East Asia", "Southeast Asia"],
    "Europe": ["Western Europe", "Eastern Europe"],
    "Americas": ["North America", "Latin America"],
    "Middle East & Africa": ["Middle East & Africa"],
    "Oceania": ["Oceania"],
}
NAMES = list(CONTINENTS)
# 9 x 5 matrix: (region probabilities) @ TO_CONTINENT = (continent probabilities)
TO_CONTINENT = np.array([[r in CONTINENTS[c] for c in NAMES] for r in REGIONS], dtype=float)
CONTINENT_OF = TO_CONTINENT.argmax(axis=1)   # continent index of each region
SHARE = TO_CONTINENT.mean(axis=0)            # share of the data per continent (Asia 3/9, ...)

N_PEOPLE = 20000
DOODLES = range(1, len(CATEGORIES) + 1)
CALIBRATION_DOODLES = [1, 6]


def simulate_people(probs, region, obj, k):
    """N_PEOPLE simulated people with k doodles each: their true region and their
    combined region probabilities (the doodles' probabilities multiplied, rescaled to 1)."""
    rng = np.random.default_rng(SEED + k)
    log_p = np.log(probs + 1e-9)
    pools = {(r, o): np.flatnonzero((region == r) & (obj == o))
             for r in range(len(REGIONS)) for o in range(len(CATEGORIES))}
    true = rng.integers(len(REGIONS), size=N_PEOPLE)
    combined = np.empty((N_PEOPLE, len(REGIONS)))
    for i, r in enumerate(true):
        objects = rng.choice(len(CATEGORIES), size=k, replace=False)
        scores = log_p[[rng.choice(pools[r, o]) for o in objects]].sum(axis=0)
        p = np.exp(scores - scores.max())     # back from log-probabilities
        combined[i] = p / p.sum()
    return true, combined


def summarize(true, combined):
    """Continent accuracy, confidence per true continent, and calibration bins."""
    cont_p = combined @ TO_CONTINENT
    true_c = CONTINENT_OF[true]
    per_continent = {
        c: {"accuracy": float((cont_p[true_c == j].argmax(1) == j).mean()),
            "avg_confidence": float(cont_p[true_c == j, j].mean())}   # average P(true continent)
        for j, c in enumerate(NAMES)
    }
    # Calibration: every "P(person is from continent c)" statement, grouped in 10% bins
    said = cont_p.ravel()
    right = (true_c[:, None] == np.arange(len(NAMES))).ravel()
    bins = []
    for lo in np.arange(0, 1, 0.1):
        inside = (said >= lo) & (said < lo + 0.1 if lo < 0.9 else said <= 1)
        if inside.sum() >= 100:  # skip bins with too few statements to be reliable
            bins.append({"bin": f"{lo:.0%}-{lo + 0.1:.0%}", "count": int(inside.sum()),
                         "said": float(said[inside].mean()), "actual": float(right[inside].mean())})
    return {"accuracy": float((cont_p.argmax(1) == true_c).mean()),
            "per_continent": per_continent, "calibration": bins}


def example(true, combined, k):
    """One simulated person from South Asia, as the app could show it."""
    i = np.flatnonzero(true == REGIONS.index("South Asia"))[0]
    cont_p = combined[i] @ TO_CONTINENT
    best = cont_p.argmax()
    top = combined[i].argmax()
    return (f"{k} doodle{'s' if k > 1 else ''} from a person from South Asia: **{cont_p[best]:.0%} {NAMES[best]}** "
            f"(starting point {SHARE[best]:.0%}); most likely region {REGIONS[top]} "
            f"({combined[i, top]:.0%}). All continents: "
            + ", ".join(f"{c} {p:.0%}" for c, p in zip(NAMES, cont_p)) + ".")


def plot_accuracy(results, path):
    plt.figure()
    for name, per_k in results.items():
        plt.plot(list(DOODLES), [per_k[str(k)]["accuracy"] * 100 for k in DOODLES], marker="o", label=name)
    plt.axhline(SHARE.max() * 100, color="gray", linestyle="--",
                label=f"Always guess Asia ({SHARE.max():.1%})")
    plt.xticks(list(DOODLES))
    plt.xlabel("Number of doodles per person (each a different object)")
    plt.ylabel("Continent accuracy (%)")
    plt.title("Guessing the continent (simulated people, test set)")
    plt.legend(loc="upper left")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_calibration(per_k, model, path):
    plt.figure(figsize=(5.5, 5.5))
    plt.plot([0, 100], [0, 100], color="gray", linestyle="--", label="Perfectly trustworthy")
    for k in CALIBRATION_DOODLES:
        bins = per_k[str(k)]["calibration"]
        plt.plot([b["said"] * 100 for b in bins], [b["actual"] * 100 for b in bins], marker="o",
                 label=f"{k} doodle{'s' if k > 1 else ''}")
    plt.xlabel("Model says: x% sure the person is from this continent")
    plt.ylabel("Actually from that continent (%)")
    plt.title(f"Can the continent percentages be trusted? ({model})")
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.legend(loc="upper left")
    plt.savefig(path, dpi=150)
    plt.close()


def write_table(results, examples, path):
    main = "Deep CNN"
    lines = [
        "# Results: continent confidence",
        "",
        "A continent's probability is the sum of its regions' probabilities. Simulated people "
        f"({N_PEOPLE:,} per row): test drawings of different objects from the same region, by "
        "different people; region probabilities multiplied across doodles.",
        "",
        "| Continent | Regions | Share of the data (starting point) |",
        "|---|---|---|",
        *[f"| {c} | {', '.join(rs)} | {SHARE[j]:.1%} |" for j, (c, rs) in enumerate(CONTINENTS.items())],
        "",
        "## Continent accuracy",
        "",
        f"Always guessing Asia: {SHARE.max():.1%}.",
        "",
        "| Doodles | " + " | ".join(results) + " |",
        "|---" * (len(results) + 1) + "|",
        *[f"| {k} | " + " | ".join(f"{results[m][str(k)]['accuracy']:.1%}" for m in results) + " |"
          for k in DOODLES],
        "",
        f"## How sure the model is of each person's true continent ({main})",
        "",
        "Average probability given to the person's true continent, next to the starting point.",
        "",
        "| True continent | Starting point | " + " | ".join(f"{k} doodle{'s' if k > 1 else ''}" for k in CALIBRATION_DOODLES) + " |",
        "|---" * (len(CALIBRATION_DOODLES) + 2) + "|",
        *[f"| {c} | {SHARE[j]:.0%} | " + " | ".join(
            f"{results[main][str(k)]['per_continent'][c]['avg_confidence']:.0%}" for k in CALIBRATION_DOODLES) + " |"
          for j, c in enumerate(NAMES)],
        "",
        f"## Calibration ({main}): can the percentages be trusted?",
        "",
        "Every \"x% sure the person is from continent c\" statement, grouped by x. "
        "Trustworthy = the actual rate matches what the model said.",
        "",
        *[line for k in CALIBRATION_DOODLES for line in (
            f"**{k} doodle{'s' if k > 1 else ''}**", "",
            "| Model said | Average said | Actually right | Statements |", "|---|---|---|---|",
            *[f"| {b['bin']} | {b['said']:.0%} | {b['actual']:.0%} | {b['count']:,} |"
              for b in results[main][str(k)]["calibration"]],
            "")],
        "## Example",
        "",
        *[f"- {e}" for e in examples],
        "",
        "Charts: `continent_accuracy.png`, `continent_calibration.png`.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    probs, region, obj = test_probs()
    probs.pop("Deep CNN, mixed training")  # deep CNN and ResNet only, to keep it readable
    results, examples = {}, []
    for model, p in probs.items():
        results[model] = {}
        for k in DOODLES:
            true, combined = simulate_people(p, region, obj, k)
            results[model][str(k)] = summarize(true, combined)
            if model == "Deep CNN" and k in CALIBRATION_DOODLES:
                examples.append(example(true, combined, k))
        print(f"{model}: continent accuracy 1 doodle {results[model]['1']['accuracy']:.1%} -> "
              f"{len(CATEGORIES)} doodles {results[model][str(len(CATEGORIES))]['accuracy']:.1%}", flush=True)

    (RESULTS_DIR / "continents.json").write_text(json.dumps(
        {"continents": CONTINENTS, "share": dict(zip(NAMES, SHARE.tolist())), "results": results}, indent=2))
    plot_accuracy(results, RESULTS_DIR / "continent_accuracy.png")
    plot_calibration(results["Deep CNN"], "Deep CNN", RESULTS_DIR / "continent_calibration.png")
    write_table(results, examples, RESULTS_DIR / "CONTINENTS.md")
    print("\n".join(examples))


if __name__ == "__main__":
    main()
