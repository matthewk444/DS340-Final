# DS 340 Final Project — Doodle Region CNN

Lauren Kang, Matthew Kim. Fall 2026. **Final deadline: Dec 8, 2026** (paper, lightning talk, demo).
GitHub: https://github.com/matthewk444/DS340-Final (branch `main`).
Proposal: `~/Downloads/Copy+of+FinalProjectProposal+DS340+F26+-+Google+Docs.pdf`.

Goal: train a CNN to predict which **world region** someone is from based on their doodle
(Google Quick, Draw! data, `countrycode` field), updating the guess live as they draw.

## Working conventions

- **Keep it simple.** Don't overbuild. UI must stay plain and neutral (white/gray, system
  font, no mascots, gradients, emoji or "AI slop" styling).
- **Plan first, wait for Matthew's OK** before building or training anything new.
- **Code style matches the class (HW2):** plain `nn.Conv2d` / `MaxPool2d` / `Linear` layers,
  DataLoaders, Adam + cross-entropy, early stopping on validation loss (patience 3), loss plots.
  Matthew restructured the code this way on Nov 19; keep new code consistent with it.
- `src/render.py` is the **single source of truth** for strokes → 64×64 image. Training,
  evaluation and the app all use it. Never re-implement rendering in JavaScript.
- This Mac has **8 GB RAM**: never run two trainings at once. Wrap long jobs in
  `caffeinate -dimsu` so the Mac doesn't sleep.
- Be honest about accuracy: region from a doodle is a weak signal. Always report numbers
  from `results/`, compared against chance (11.1%).
- Commit regularly; Matthew pushes (or asks Claude to push).

## How to run

```bash
.venv/bin/python -m src.download                        # stream Quick Draw, balanced sample -> data/*.json.gz
.venv/bin/python -m src.prepare                         # balance, render data/images.npy, 80/10/10 split
.venv/bin/python -m src.train --model deep              # region CNN (also: --model small)
.venv/bin/python -m src.train --model small --target object   # what is drawn
.venv/bin/python -m src.evaluate                        # baselines + test metrics -> results/RESULTS.md
.venv/bin/python -m uvicorn app.server:app --port 8340  # drawing UI at http://localhost:8340
```

Port 8000 is taken by another project on this Mac; the app uses **8340**.

## Data

- 10 objects: house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face.
- 9 regions (`src/regions.py`): North America, Latin America, Western Europe, Eastern Europe,
  Middle East & Africa, South Asia, East Asia, Southeast Asia, Oceania.
- Only "recognized" drawings. Balanced per object (each region capped at the smallest
  region's count, usually South Asia): 122,760 drawings, 13,640 per region.
- Split 98,208 / 12,276 / 12,276, stratified by object × region. `data/` is gitignored.

## Status (as of Dec 2, 2026)

### Done
| Proposal item | Status |
|---|---|
| Part 1: data, regions, balancing, splits | Done |
| Part 2: CNN vs. baselines | Done |
| Variation: smaller vs. deeper CNN | Done |
| Drawing UI with live predictions | Done: predicted region + % confidence, region bars, "looks like" object guess |
| Extra: object recognition CNN | Done: 93.0% test accuracy (10 objects) |

Region results (test set, 12,276 drawings, chance 11.1%):

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression (28×28 pixels) | 13.7% | |
| Small CNN | 15.5% | 41.0% |
| **Deep CNN** | **17.0%** | 44.3% |

- Best regions: North America 38%, East Asia 34%, South Asia 32%, Eastern Europe 29%.
  Near zero: Western Europe 0.3%, Southeast Asia 1.5%, Oceania 6%.
- Most telling objects: power outlet 21%, tree 20%.
- The class-style models are slightly worse than the earlier version (deep 17.0% vs 18.2%,
  object 93% vs 97%): no batch norm, early stopping at epoch 6–9. Small CNN has 3.7M params
  (almost all in fc1) and overfits from epoch ~4.

### Not done yet (proposal Part 3, planned Nov 18–27)
1. Partial drawings: images at 25 / 50 / 75 / 100% complete.
2. Accuracy vs. completeness on the test set.
3. Training on complete-only vs. mixed partial + complete drawings.
4. Per-object vs. combined training.

Then paper, lightning talk, demo (Dec 4–8).

## Next steps (priority order)

1. **Partial-drawing experiment (must do: core proposal item).**
   - Add a `fraction` argument to `render()`: keep the first X% of points in drawing order.
   - Evaluate the current deep model on the test set at 25/50/75/100% (no retraining).
   - Train a deep model on mixed data (each training drawing at a random fraction of
     25/50/75/100%) and compare it to the complete-only model at each fraction.
   - Output: table + line chart (accuracy vs. % complete, one line per training method).
     This is the paper's main figure.
2. **Per-object vs. combined.** Train a region model on power outlet only (~9k drawings) and
   compare with the combined model on power outlet test drawings.
3. **Optional model improvements:** batch norm after each conv (earlier version gained ~1 pt);
   learning-rate decay; more objects (20 objects ≈ 2× data, the biggest likely gain, ~1.5 h
   training). More objects for the "looks like" model only (e.g. 50) was also discussed.
4. **Optional demo idea:** combine several doodles from one user by multiplying their region
   probabilities. An earlier prototype's simulation went from ~24% (1 doodle) to ~47% (6).

Suggested schedule: Dec 2–3 steps 1–2; Dec 4 optional tweaks, then freeze results;
Dec 4–8 paper, talk, demo rehearsal.

Already in `results/` for the paper: loss curves (`loss_*.png`), confusion matrix,
sample drawings (`samples.png`), `RESULTS.md`, `metrics.json`. Missing: the
accuracy-vs-completeness chart.

## Code sources (must be disclosed in the paper)

- Quick, Draw! dataset docs; reference project https://github.com/elleryqueenhomels/google_sketcher.
- Claude helped write the pipeline, training code and UI; the team restructured the model and
  training code into the class style. Document our own changes in the README and paper.
