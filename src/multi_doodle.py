"""Does asking for more doodles help? Combine several doodles from one "person".

Quick, Draw! doesn't say which drawings come from the same person, so we simulate people:
pick a region, pick k different objects, and take one test drawing of each object from
that region. The person's guess combines the k doodles by multiplying the model's region
probabilities (adding the log-probabilities), then picks the most likely region.

Caveat: the k drawings come from different people of the same region, not one person.

Writes results/multi_doodle.json, results/MULTI_DOODLE.md and results/multi_doodle.png.

Run:  python -m src.multi_doodle
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CATEGORIES, RESULTS_DIR, SEED
from .data import load
from .evaluate import cnn_predict
from .pretrained import CHECKPOINT, PretrainedResNet, make_loader, predict_probs
from .regions import REGIONS
from .train import device

N_PEOPLE = 20000                          # simulated people per number of doodles
DOODLES = range(1, len(CATEGORIES) + 1)   # 1 to 10 doodles, each of a different object


def test_probs():
    """Each model's 9 region probabilities for every test drawing."""
    images, meta = load()
    labels, test = meta["region"], meta["test"]
    probs = {
        "Deep CNN": cnn_predict("deep", images, labels, test),
        "Deep CNN, mixed training": cnn_predict("deep", images, labels, test, data="mixed"),
    }
    if CHECKPOINT.exists():  # the fine-tuned ResNet isn't in git; made by src.pretrained finetune
        model = PretrainedResNet().to(device)
        model.load_state_dict(torch.load(CHECKPOINT, map_location=device)["model"])
        probs["ResNet-18 fine-tuned"] = predict_probs(model, make_loader(images, labels, test, batch_size=512))
    return probs, labels[test], meta["object"][test]


def simulate(probs, region, obj, k):
    """Accuracy and top-3 of the combined guess for N_PEOPLE simulated people with k doodles each."""
    rng = np.random.default_rng(SEED + k)  # same people for every model, so models are compared fairly
    log_p = np.log(probs + 1e-9)
    # test drawings of each (region, object) pair, to pick doodles from
    pools = {(r, o): np.flatnonzero((region == r) & (obj == o))
             for r in range(len(REGIONS)) for o in range(len(CATEGORIES))}
    correct = top3 = 0
    for _ in range(N_PEOPLE):
        r = rng.integers(len(REGIONS))                                 # the person's true region
        objects = rng.choice(len(CATEGORIES), size=k, replace=False)   # k different objects
        picks = [rng.choice(pools[r, o]) for o in objects]             # one drawing of each
        scores = log_p[picks].sum(axis=0)                              # = multiplying the probabilities
        correct += scores.argmax() == r
        top3 += r in np.argsort(-scores)[:3]
    return correct / N_PEOPLE, top3 / N_PEOPLE


def plot(results, path):
    plt.figure()
    for name, rows in results.items():
        plt.plot(list(DOODLES), [row["accuracy"] * 100 for row in rows], marker="o", label=name)
    plt.axhline(100 / len(REGIONS), color="gray", linestyle="--", label=f"Chance ({100 / len(REGIONS):.1f}%)")
    plt.xticks(list(DOODLES))
    plt.xlabel("Number of doodles per person (each a different object)")
    plt.ylabel("Region accuracy (%)")
    plt.title("Combining several doodles (simulated people, test set)")
    plt.legend(loc="upper left")
    plt.savefig(path, dpi=150)
    plt.close()


def write_table(results, path):
    names = list(results)
    lines = [
        "# Results: several doodles per person",
        "",
        f"Region accuracy when a person's doodles are combined (probabilities multiplied). "
        f"{N_PEOPLE:,} simulated people per row; each person's doodles are test drawings of "
        f"different objects from the same region, by different people. Chance = {1 / len(REGIONS):.1%}. "
        "Top-3 in brackets.",
        "",
        "| Doodles | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
        *[f"| {k} | " + " | ".join(f"{results[n][i]['accuracy']:.1%} ({results[n][i]['top3']:.1%})"
                                   for n in names) + " |"
          for i, k in enumerate(DOODLES)],
        "",
        "Chart: `multi_doodle.png`.",
    ]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:-2]))


def main():
    probs, region, obj = test_probs()
    results = {}
    for name, p in probs.items():
        results[name] = []
        for k in DOODLES:
            accuracy, top3 = simulate(p, region, obj, k)
            results[name].append({"doodles": k, "accuracy": accuracy, "top3": top3})
        print(f"{name}: 1 doodle {results[name][0]['accuracy']:.1%} -> "
              f"{len(CATEGORIES)} doodles {results[name][-1]['accuracy']:.1%}", flush=True)

    (RESULTS_DIR / "multi_doodle.json").write_text(json.dumps(
        {"people_per_row": N_PEOPLE, "chance": 1 / len(REGIONS), "results": results}, indent=2))
    write_table(results, RESULTS_DIR / "MULTI_DOODLE.md")
    plot(results, RESULTS_DIR / "multi_doodle.png")


if __name__ == "__main__":
    main()
