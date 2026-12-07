# DS 340 Final Project — Doodle Region CNN

Lauren Kang, Matthew Kim. Fall 2026. **Final deadline: Dec 8, 2026** (paper, lightning talk, demo).
GitHub: https://github.com/matthewk444/DS340-Final (branch `main`).
Proposal: `~/Downloads/Copy+of+FinalProjectProposal+DS340+F26+-+Google+Docs.pdf`.

Goal: train a CNN to predict which **world region** someone is from based on their doodle
(Google Quick, Draw! data, `countrycode` field), updating the guess live as they draw.

**Decision (Dec 5, Matthew and Lauren):** the game guesses **continents** instead of the 9 regions
(too many). Option 1: no retraining; the 9-region models stay, and the app adds region
probabilities up into 5 continents (`src/continents.py`). A round is 6 drawings of anything
(no "draw a X" prompts), combined by multiplying region probabilities; a dropdown shows how
each continent's percentage adds up from its regions. A world map (`app/map.svg`, built once by
`app/make_map.py` from Natural Earth, countries grouped by `src/regions.py`) colors only the top
continent, its regions in heat colors by probability (light yellow → dark red; Matthew asked for color here), with a pin on the most likely region. Experiments stay at region level;
continents are the game's output (experiments 6–7).

## Working conventions

- **Keep it simple.** Don't overbuild.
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
.venv/bin/python -m src.partial render                  # partial test set + data/images_mixed.npy
.venv/bin/python -m src.train --model deep --data mixed # deep CNN on mixed partial + complete
.venv/bin/python -m src.partial evaluate                # -> results/PARTIAL.md + chart
.venv/bin/python -m src.train_f25                       # deep CNN on 25% drawings only (also f50, f75; ~10 min each)
.venv/bin/python -m src.pretrained linear              # ResNet-18 frozen + logreg (~1 min)
.venv/bin/python -m src.pretrained finetune            # ResNet-18 fine-tuned (~15 min) -> PRETRAINED.md
.venv/bin/python -m src.multi_doodle                   # several doodles per person (~30 s) -> MULTI_DOODLE.md
.venv/bin/python -m src.multi_doodle_regions           # the same, by region, 1 vs 6 doodles -> MULTI_DOODLE_REGIONS.md
.venv/bin/python -m src.continents                     # continent confidence + calibration -> CONTINENTS.md
.venv/bin/python -m src.train_3ch                      # 3-channel images (ink+order+direction) + deep CNN (~15 min)
.venv/bin/python -m src.evaluate_3ch                   # 1 vs 3 channels -> THREE_CHANNEL.md, three_channel.png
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
| Part 3: partial drawings, complete vs. mixed training | Done (Dec 2), see below |
| Part 3 extension: one model per stage (25/50/75% only) | Done (Dec 2), see below |
| Bonus: pretrained ResNet-18 (frozen, fine-tuned) | Done (Dec 2), see "Experiments with other models" |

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

Partial drawings (Part 3, `results/PARTIAL.md`, `accuracy_vs_completeness.png`): first X% of
points in drawing order, re-scaled to fill the box like the app (`render(..., fraction=)`).
Deep CNN, test accuracy (chance 11.1%; std. error about ±0.3 pt):

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| complete only (`cnn_deep.pt`) | 12.1% | 13.7% | 15.0% | 17.0% |
| mixed, each drawing at a random 25/50/75/100% (`cnn_deep_mixed.pt`) | 14.1% | 15.8% | 16.1% | 15.7% |

- The mixed model is better on unfinished drawings (+1–2 pt) and worse on complete ones (−1.3 pt).
  Only a quarter of its training drawings were complete; best validation loss at epoch 7.
- "X% of points" is not exactly X% of the ink (simplified strokes aren't evenly spaced).
- The app still uses `cnn_deep.pt`. Using the mixed model instead (better while drawing) is an open choice.

One model per stage (`src/train_f25.py` / `f50` / `f75`, shared `src/fraction_models.py`,
`results/FRACTION_MODELS.md`, `train_vs_test_fraction.png`). Same DeepCNN and settings, only the
training images differ. Matthew wanted one file per model and existing files left unchanged.

| Trained on ↓ / tested on → | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **15.4%** | 14.0% | 12.9% | 12.9% |
| 50% only | 13.8% | **16.3%** | 16.2% | 15.0% |
| 75% only | 12.5% | 15.3% | **17.0%** | 16.7% |
| 100% only (complete) | 12.1% | 13.7% | 15.0% | **17.0%** |
| mixed 25/50/75/100% | 14.1% | 15.8% | 16.1% | 15.7% |

- The specialist is best at its own stage in every column; mixed is 0.5–1.3 pt behind each.
- The 25% specialist gets 15.4% at 25% (normal model 12.1%): early drawings do carry signal.
- The app can't know how far along a drawing is, so mixed stays the practical live model.

Several doodles by region (`src/multi_doodle_regions.py`, deep CNN, 1 → 6 doodles): South Asia
32 → 57%, North America 38 → 55%, East Asia 33 → 46%, Southeast Asia 2 → 11% (mostly called
South/East Asia), Western Europe stays 0% (never guessed). Right continent: Asia 53 → 71%
(starting point 33%).

Continent confidence (`src/continents.py`, `results/CONTINENTS.md`): continent probability = sum
of its regions (Asia, Europe, Americas, Middle East & Africa, Oceania; starting points 33/22/22/11/11%).
Continent accuracy 1 → 10 doodles: deep 36 → 52%, ResNet 39 → 64%. Calibration is good (said 75%
→ right 75%), so "x% sure this person is Asian" is honest. No temperature scaling (Matthew: skip).

3-channel input (Dec 7, `src/render.py` `render3`, `src/train_3ch.py`, `src/evaluate_3ch.py`,
`results/THREE_CHANNEL.md`, `three_channel.png`): channels = ink, drawing order (early dim, late
bright), stroke direction (each stroke dim → bright), so the CNN can see e.g. which way a circle
is drawn. Same DeepCNN (`in_channels=3`) and settings; `data/images3.npy` is 1.5 GB.
Idea taken from Matthew's other repo `~/DS340-Final-Project` (its numbers are not ours).

| Deep CNN | 1 doodle | top-3 | 6 doodles | top-3 (6) | continent, 6 doodles |
|---|---|---|---|---|---|
| 1 channel (`cnn_deep.pt`) | 17.0% | 44.3% | 28.6% | 60.5% | 46.7% |
| 3 channels (`cnn_deep_3ch.pt`) | **19.8%** | **47.8%** | **32.6%** | **66.9%** | **51.9%** |

- Better on every object and at every drawing stage (25% → 100%: 13.1 / 15.9 / 18.3 / 19.8%).
- Big region shifts: Middle East & Africa 6 → 25%, East Asia 34 → 48%; South Asia 32 → 21%.
- In the raw strokes, 35% of East Asian face outlines are drawn clockwise vs. 11–14% in
  North America / Europe (Middle East & Africa 27%): the habit is real in our data.
- Not yet: app still uses `cnn_deep.pt`; mixed / 25–75% / ResNet models are still 1-channel.

### Not done yet
- Per-object vs. combined training (proposal Part 3, last item).
- Paper, lightning talk, demo (Dec 4–8).

## Next steps (priority order)

1. **Per-object vs. combined.** Train a region model on power outlet only (~9k drawings) and
   compare with the combined model on power outlet test drawings.
2. **Optional model improvements:** batch norm after each conv (earlier version gained ~1 pt);
   learning-rate decay; more objects (20 objects ≈ 2× data, the biggest likely gain, ~1.5 h
   training). More objects for the "looks like" model only (e.g. 50) was also discussed.
3. **Several doodles per person: simulation done (Dec 2)**, `src/multi_doodle.py`,
   `results/MULTI_DOODLE.md`, `multi_doodle.png`. Doodles of different objects from the same
   region (different people; Quick Draw has no user ids), region probabilities multiplied:

| Doodles per person | Deep CNN | Deep CNN, mixed | ResNet-18 fine-tuned |
|---|---|---|---|
| 1 | 16.6% | 15.3% | 21.9% |
| 2 | 20.2% | 17.8% | 27.0% |
| 3 | 22.6% | 19.8% | 31.3% |
| 5 | 27.5% | 22.9% | 38.3% |
| 10 | 34.7% | 29.6% | **50.8%** |

   Open: show the combined guess in the app (ask for 3–5 objects).
4. **Experiments with other models:** ResNet-18 done (fine-tuned 21.7% vs. our 17.0%).
   Open: ResNet-18 from random weights as a control, BEiT sketch model. See the section below.

Suggested schedule: Dec 2–3 step 1; Dec 4 optional tweaks, then freeze results;
Dec 4–8 paper, talk, demo rehearsal.

## Experiments with other models (pretrained, transfer learning)

Status: **ResNet-18 done (Dec 2)**, `src/pretrained.py`, `results/PRETRAINED.md`. Bonus experiment,
not in the proposal. BEiT and a from-scratch ResNet-18 control not started (plan + OK first).

Results (test set, 12,276 drawings, chance 11.1%):

| Method | Pretrained on | Accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels | none | 13.7% | |
| Deep CNN from scratch (ours) | none | 17.0% | 44.3% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.5% | 43.8% |
| **ResNet-18 fine-tuned (all layers, Adam lr 1e-4)** | ImageNet photos | **21.7%** | **50.7%** |

- Fine-tuning gains +4.7 pt over our CNN, far beyond noise (±0.3 pt). Best val loss at
  epoch 3, then it overfits fast (train accuracy 50% by epoch 6); ~2 min/epoch on the M3.
- Even frozen photo features match our CNN, and they spread guesses over all regions
  (8–34% per region) instead of 4 favorites (ours: Western Europe 0.3%, SE Asia 1.5%).
- Caveat: ResNet-18 is also a bigger network with batch norm, so part of the gain may be
  the architecture, not the pretraining. A ResNet-18 trained from random weights would
  separate the two (one more ~15 min run).
- Inputs: 64×64, inverted to black ink on white, grayscale repeated to 3 channels,
  ImageNet mean/std (`to_imagenet`). The 45 MB checkpoint is gitignored.

**Question:** no pretrained model predicts *region* from doodles; all available ones were
trained to recognize *objects*. So this is transfer learning, and it asks: do features
learned for *what* is drawn help with *who* drew it, or does object training throw away
the drawing-style details we need? Either answer is a finding for the paper.

**Candidate models**

| Model | Pretrained on | Verdict |
|---|---|---|
| ResNet-18 (`torchvision.models.resnet18(weights="DEFAULT")`) | ImageNet photos | **Use first.** 11M params, easy to fine-tune at 64×64 on this Mac. |
| `kmewhort/beit-sketch-classifier` (Hugging Face, Apache-2.0) | ~10% of Quick Draw, object recognition (~81% on its eval set) | **Use second** if time. 86M params, 224×224 RGB input: only practical as a frozen feature extractor on a subset. Loads with `AutoImageProcessor` / `AutoModelForImageClassification`. |
| `WinKawaks/SketchXAI-Base-QuickDraw30` | Quick Draw (apparently 30 classes) | Skip: needs a nonstandard model class (`ViTForSketchClassification`), thin model card. |
| google_sketcher (cited in proposal) | Quick Draw, 345 classes | Skip: 2018 TensorFlow/Keras, needs conversion. Mention as related work. |
| CLIP zero-shot ("a drawing by someone from Japan") | Image–text pairs | Skip: likely near chance. |

**Planned comparison** (same 9 regions, same 12,276-drawing test set, same metrics):

1. Our deep CNN from scratch: already done, 17.0%.
2. ResNet-18 frozen + logistic regression: extract ImageNet features once, fit a classifier. Cheap.
3. ResNet-18 fine-tuned (standard transfer learning): ~30–60 min.
4. BEiT sketch model frozen + logistic regression, on a subset (e.g. 20k training drawings), if time.

Output: one table (from scratch vs. pretrained on photos vs. pretrained on sketches).
Expectation: fine-tuned ResNet-18 near our CNN, maybe slightly above.

**Implementation notes**
- Put it in a new `src/pretrained.py`; don't change the existing training files.
- Grayscale → 3 channels (repeat the channel) and use ImageNet mean/std normalization for
  ResNet-18; BEiT needs 224×224 input via its own image processor.
- Watch the 8 GB RAM: extract features in batches, keep images uint8 until each batch.
- Needs `transformers` installed for BEiT only.
- Priority: after per-object vs. combined; ResNet-18 (steps 2–3) first, BEiT only if time.

Sources: https://huggingface.co/kmewhort/beit-sketch-classifier,
https://huggingface.co/WinKawaks/SketchXAI-Base-QuickDraw30,
https://github.com/coder-drinker/google_sketcher (fork of the cited repo),
https://arxiv.org/pdf/1910.06038v2.pdf (linear probes on QuickDraw),
https://ar5iv.arxiv.org/html/1502.00254 (ImageNet CNN features on sketches).

## Results for the paper

Already in `results/` for the paper: loss curves (`loss_*.png`), confusion matrix,
sample drawings (`samples.png`), `RESULTS.md`, `metrics.json`, and for Part 3
`accuracy_vs_completeness.png` (main figure), `partial_samples.png`, `PARTIAL.md`, `partial.json`.

## Code sources (must be disclosed in the paper)

- Quick, Draw! dataset docs; reference project https://github.com/elleryqueenhomels/google_sketcher.
- Map shapes: Natural Earth 1:110m countries (public domain), in `app/map.svg`.
- Claude helped write the pipeline, training code and UI; the team restructured the model and
  training code into the class style. Document our own changes in the README and paper.
