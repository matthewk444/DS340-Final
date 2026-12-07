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
continent, its regions in colors by probability (peach → pink → lavender → deep plum, matching the glass UI; Matthew asked for color here), with a pin on the most likely region. Experiments stay at region level;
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
.venv/bin/python -m src.train_f25                       # deep CNN on 25% drawings only (also f50, f75; ~12 min each)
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

- 15 objects: house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face,
  snowman, sun, hat, bicycle, teapot (the last 5 added Dec 7; everything was re-run on 15).
- 9 regions (`src/regions.py`): North America, Latin America, Western Europe, Eastern Europe,
  Middle East & Africa, South Asia, East Asia, Southeast Asia, Oceania.
- Only "recognized" drawings. Balanced per object (each region capped at the smallest
  region's count, usually South Asia): 191,970 drawings, 21,330 per region.
- Split 153,576 / 19,197 / 19,197, stratified by object × region. `data/` is gitignored.

## Status (as of Dec 7, 2026; all numbers below are on 15 objects)

### Done
| Proposal item | Status |
|---|---|
| Part 1: data, regions, balancing, splits | Done |
| Part 2: CNN vs. baselines | Done |
| Variation: smaller vs. deeper CNN | Done |
| Drawing UI with live predictions | Done: predicted region + % confidence, region bars, "looks like" object guess |
| Extra: object recognition CNN | Done: 92.6% test accuracy (15 objects) |
| Part 3: partial drawings, complete vs. mixed training | Done (Dec 2), see below |
| Part 3 extension: one model per stage (25/50/75% only) | Done (Dec 2), see below |
| Bonus: pretrained ResNet-18 (frozen, fine-tuned) | Done (Dec 2), see "Experiments with other models" |

Region results (test set, 19,197 drawings, chance 11.1%):

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression (28×28 pixels) | 12.6% | |
| Small CNN | 15.1% | 40.6% |
| **Deep CNN** | **17.1%** | 43.7% |

- Best regions: East Asia 40%, South Asia 31%, Eastern Europe 31%, North America 30%.
  Near zero: Western Europe 1.5%, Southeast Asia 1.7%, Latin America 2.1%.
- Most telling objects: power outlet 22.5%, snowman 21.6%; least: bicycle 13.0%.
- 10 → 15 objects (1.56× the data) did not help: deep 17.0% → 17.1%, small 15.5% → 15.1%.
- Small CNN has 3.7M params (almost all in fc1) and overfits after epoch 4; deep stopped at 12
  (best epoch 9).

Partial drawings (Part 3, `results/PARTIAL.md`, `accuracy_vs_completeness.png`): first X% of
points in drawing order, re-scaled to fill the box like the app (`render(..., fraction=)`).
Deep CNN, test accuracy (chance 11.1%; std. error about ±0.3 pt):

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| complete only (`cnn_deep.pt`) | 12.4% | 13.4% | 15.4% | 17.1% |
| mixed, each drawing at a random 25/50/75/100% (`cnn_deep_mixed.pt`) | 13.3% | 14.3% | 14.9% | 15.1% |

- The mixed model is better on early drawings (+0.9 pt at 25% and 50%) and worse from 75% on
  (−2.0 pt on complete ones). Only a quarter of its training drawings were complete; best
  validation loss at epoch 10.
- "X% of points" is not exactly X% of the ink (simplified strokes aren't evenly spaced).
- The app still uses `cnn_deep.pt`. Using the mixed model instead (better while drawing) is an open choice.

One model per stage (`src/train_f25.py` / `f50` / `f75`, shared `src/fraction_models.py`,
`results/FRACTION_MODELS.md`, `train_vs_test_fraction.png`). Same DeepCNN and settings, only the
training images differ. Matthew wanted one file per model and existing files left unchanged.

| Trained on ↓ / tested on → | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **16.0%** | 14.2% | 12.9% | 11.8% |
| 50% only | 13.3% | **15.2%** | 14.3% | 13.2% |
| 75% only | 12.2% | 14.4% | **15.6%** | 14.7% |
| 100% only (complete) | 12.4% | 13.4% | 15.4% | **17.1%** |
| mixed 25/50/75/100% | 13.3% | 14.3% | 14.9% | 15.1% |

- The specialist is best at its own stage in every column (at 75% only by 0.2 pt, within
  noise); mixed is 0.7–2.7 pt behind each.
- The 25% specialist gets 16.0% at 25% (normal model 12.4%): early drawings do carry signal.
- The app can't know how far along a drawing is, so mixed stays the practical live model.

Several doodles by region (`src/multi_doodle_regions.py`, deep CNN, 1 → 6 doodles): East Asia
41 → 63%, South Asia 31 → 42%, North America 31 → 42%, Middle East & Africa 6 → 22%, Southeast
Asia 2 → 14% (mostly called East Asia), Western Europe 2 → 9%, Eastern Europe 32 → 28% (the only
drop). Right continent: Asia 54 → 69% (starting point 33%).

Continent confidence (`src/continents.py`, `results/CONTINENTS.md`): continent probability = sum
of its regions (Asia, Europe, Americas, Middle East & Africa, Oceania; starting points 33/22/22/11/11%).
Continent accuracy 1 → 6 → 15 doodles: deep 35 → 45 → 54%, ResNet 38 → 54 → 66%. Calibration is
good up to 50% and a bit over-confident above (6 doodles: said 75% → right 70%), so "x% sure this
person is Asian" is roughly honest. No temperature scaling (Matthew: skip).

3-channel input (Dec 7, `src/render.py` `render3`, `src/train_3ch.py`, `src/evaluate_3ch.py`,
`results/THREE_CHANNEL.md`, `three_channel.png`): channels = ink, drawing order (early dim, late
bright), stroke direction (each stroke dim → bright), so the CNN can see e.g. which way a circle
is drawn. Same DeepCNN (`in_channels=3`) and settings; `data/images3.npy` is 2.4 GB.
Idea taken from Matthew's other repo `~/DS340-Final-Project` (its numbers are not ours).

| Deep CNN | 1 doodle | top-3 | 6 doodles | top-3 (6) | continent, 6 doodles |
|---|---|---|---|---|---|
| 1 channel (`cnn_deep.pt`) | 17.1% | 43.7% | 26.9% | 58.3% | 44.7% |
| 3 channels (`cnn_deep_3ch.pt`) | **18.6%** | **46.2%** | **29.8%** | **63.2%** | **48.9%** |

- Better at every drawing stage (25% → 100%: 12.9 / 15.1 / 17.1 / 18.6%) and on 11 of 15
  objects (biggest: bicycle 13.0 → 18.2%; slightly worse on power outlet, mailbox, face, hat).
- Big region shifts: Middle East & Africa 6 → 27%, Eastern Europe 31 → 37%; Oceania 12 → 1%.
- With 10 objects the gain was larger (17.0 → 19.8%).
- In the raw strokes, 35% of East Asian face outlines are drawn clockwise vs. 11–14% in
  North America / Europe (Middle East & Africa 27%): the habit is real in our data.
- Not yet: app still uses `cnn_deep.pt`; mixed / 25–75% / ResNet models are still 1-channel.

### Not done yet
- Per-object vs. combined training (proposal Part 3, last item).
- Paper, lightning talk, demo (Dec 4–8).

## Next steps (priority order)

1. **Per-object vs. combined.** Train a region model on power outlet only (~9k drawings) and
   compare with the combined model on power outlet test drawings.
2. **Optional model improvements:** learning-rate decay. More objects: done Dec 7 (10 → 15,
   1.56× the data), no gain for the deep CNN (17.0% → 17.1%). Batch norm was tried Dec 6 and
   dropped (no gain after 3 epochs; Matthew: not needed).
3. **Several doodles per person: simulation done (Dec 2)**, `src/multi_doodle.py`,
   `results/MULTI_DOODLE.md`, `multi_doodle.png`. Doodles of different objects from the same
   region (different people; Quick Draw has no user ids), region probabilities multiplied:

| Doodles per person | Deep CNN | Deep CNN, mixed | ResNet-18 fine-tuned |
|---|---|---|---|
| 1 | 17.4% | 15.1% | 20.9% |
| 3 | 22.2% | 18.0% | 29.8% |
| 6 | 26.9% | 20.0% | 39.0% |
| 10 | 32.0% | 21.5% | 48.1% |
| 15 | 37.5% | 23.3% | **55.1%** |

   The app combines a round of 6 drawings (done Dec 5).
4. **Experiments with other models:** ResNet-18 done (fine-tuned 20.7% vs. our 17.1%).
   Open: ResNet-18 from random weights as a control, BEiT sketch model. See the section below.

Suggested schedule: Dec 2–3 step 1; Dec 4 optional tweaks, then freeze results;
Dec 4–8 paper, talk, demo rehearsal.

## Experiments with other models (pretrained, transfer learning)

Status: **ResNet-18 done (Dec 2)**, `src/pretrained.py`, `results/PRETRAINED.md`. Bonus experiment,
not in the proposal. BEiT and a from-scratch ResNet-18 control not started (plan + OK first).

Results (test set, 19,197 drawings, chance 11.1%):

| Method | Pretrained on | Accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels | none | 12.6% | |
| Deep CNN from scratch (ours) | none | 17.1% | 43.7% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.0% | 42.7% |
| **ResNet-18 fine-tuned (all layers, Adam lr 1e-4)** | ImageNet photos | **20.7%** | **49.7%** |

- Fine-tuning gains +3.6 pt over our CNN, far beyond noise (±0.3 pt). Best val loss at
  epoch 3, then it overfits fast (train accuracy 43% by epoch 6); ~2.5 min/epoch on the M3.
- Even frozen photo features match our CNN, and they spread guesses over all regions
  (7–34% per region) instead of 4 favorites (ours: Western Europe 1.5%, SE Asia 1.7%).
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

**Planned comparison** (same 9 regions, same 19,197-drawing test set, same metrics):

1. Our deep CNN from scratch: already done, 17.1%.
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
