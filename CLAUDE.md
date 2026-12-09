# DS 340 Final Project — Doodle Region CNN

Lauren Kang, Matthew Kim. Fall 2026. **Final deadline: Dec 8, 2026** (paper, lightning talk, demo).
GitHub: https://github.com/matthewk444/DS340-Final (branch `main`).
Proposal: `~/Downloads/Copy+of+FinalProjectProposal+DS340+F26+-+Google+Docs.pdf`.

Goal: a CNN that guesses which **world region** someone is from by their doodle
(Google Quick, Draw!, `countrycode` field), updating live as they draw.

**The game guesses continents** (decided Dec 5): the 9-region models stay; the app sums region
probabilities into 5 continents (`src/continents.py`). A round is 6 drawings of anything,
combined by multiplying region probabilities; a dropdown shows how each continent adds up. The
map (`app/map.svg`, built by `app/make_map.py` from Natural Earth) colors only the top continent,
its regions shaded by probability (peach → pink → lavender → deep plum, matching the glass UI),
with a navy pin on the most likely region. Experiments stay at region level.

## Working conventions

- **Keep it simple.** Don't overbuild.
- **Plan first, wait for Matthew's OK** before building or training anything new.
- **Code style matches the class (HW2):** plain `nn.Conv2d` / `MaxPool2d` / `Linear`, DataLoaders,
  Adam + cross-entropy, early stopping on validation loss (patience 3), loss plots.
- `src/render.py` is the **single source of truth** for strokes → 64×64 image (training,
  evaluation and the app). Never re-implement rendering in JavaScript.
- This Mac has **8 GB RAM**: never run two trainings at once. Wrap long jobs in `caffeinate -dimsu`.
- Be honest about accuracy: region from a doodle is a weak signal. Always report numbers from
  `results/`, compared against chance (11.1%).
- `~/DS340-Final-Project` is a separate repo; never mix its numbers into this one.
- Commit regularly; Matthew pushes (or asks Claude to push).

## How to run

```bash
.venv/bin/python -m src.download                        # balanced sample -> data/*.json.gz
.venv/bin/python -m src.prepare                         # render data/images.npy, 80/10/10 split
.venv/bin/python -m src.train --model deep              # region CNN (also --model small; --target object)
.venv/bin/python -m src.evaluate                        # baselines + test metrics -> RESULTS.md
.venv/bin/python -m uvicorn app.server:app --port 8340  # the game at http://localhost:8340
```

Every experiment's command is in `experiments.md` ("How to re-run everything"). Port 8000 is
taken by another project; the app uses **8340**. Big intermediate arrays (`images3.npy`,
`images_f*.npy`, `images_mixed.npy`, `test_partial.npy`) were deleted Dec 8; their scripts rebuild them.

## Data

- 15 objects: house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face, snowman,
  sun, hat, bicycle, teapot (last 5 added Dec 7; everything re-run on 15).
- 9 regions (`src/regions.py`): North America, Latin America, Western Europe, Eastern Europe,
  Middle East & Africa, South Asia, East Asia, Southeast Asia, Oceania.
- Recognized drawings only, balanced per object: 191,970 drawings, 21,330 per region.
  Split 153,576 / 19,197 / 19,197, stratified by object × region. `data/` is gitignored.

## Status (Dec 8)

All results and their meaning: **`experiments.md`**. Headline numbers (test set, chance 11.1%):

| Model | Accuracy | Top-3 |
|---|---|---|
| Logistic regression | 12.6% | |
| Small CNN | 15.1% | 40.6% |
| Deep CNN (`cnn_deep.pt`, used by the app) | 17.1% | 43.7% |
| Deep CNN, 3 channels (`cnn_deep_3ch.pt`) | 18.6% | 46.2% |
| ResNet-18 fine-tuned (45 MB, gitignored) | **20.7%** | **49.7%** |

Also done: object CNN 92.6% (`cnn_small_object.pt`, used by the app), partial drawings
(mixed and per-stage models), several doodles per person (ResNet 55.1% with 15), continent
confidence (66% with 15 doodles, roughly calibrated), glass UI (Dec 8).

**Not done:** per-object vs. combined training (proposal Part 3); ResNet-18 from random weights
(control); the app still uses the 1-channel deep CNN.

**Paper:** first draft in Tab 2 of the team's Google Doc (MLA, ≤ 10 pages, ≤ 8 figures/tables).

## Code sources (must be disclosed in the paper)

- Quick, Draw! dataset docs; reference project https://github.com/elleryqueenhomels/google_sketcher.
- ResNet-18 ImageNet weights from torchvision. Map: Natural Earth 1:110m countries (public domain).
- Claude helped write the pipeline, training code and UI; the team restructured the model and
  training code into the class style.
