# Experiments

What we tested and what it means. All files are in [`results/`](results/).

**How to read the numbers**
- Test set: 19,197 drawings (15 objects, 9 balanced regions) that no model saw in training.
- **Chance is 11.1%** (top-3: 33.3%). Noise is about ±0.3 points, so gaps under ~1 point can be luck.
- Loss plots (`loss_*.png`): if training loss falls while validation loss rises, the model is
  overfitting; early stopping keeps the epoch with the lowest validation loss.

| # | Experiment | Main result | Files |
|---|---|---|---|
| 1 | Baselines vs. CNNs | Deep CNN 17.1% vs. logistic regression 12.6% | `RESULTS.md`, `confusion_matrix.png` |
| 2 | Small vs. deep CNN | Deep wins with 8× fewer parameters | `loss_small_region.png`, `loss_deep_region.png` |
| 3 | Object recognition | 92.6% at *what* was drawn | `RESULTS.md` |
| 4 | Partial drawings | Mixed training helps early, hurts at 100% | `accuracy_vs_completeness.png`, `PARTIAL.md` |
| 4b | One model per stage | Each specialist wins at its own stage | `train_vs_test_fraction.png`, `FRACTION_MODELS.md` |
| 5 | Pretrained ResNet-18 | Best single doodle: 20.7% | `PRETRAINED.md` |
| 6 | Several doodles per person | 55.1% with 15 doodles | `multi_doodle.png`, `MULTI_DOODLE*.md` |
| 7 | Continent confidence | Right continent 66% with 15 doodles; roughly honest % | `continent_*.png`, `CONTINENTS.md` |
| 8 | 3-channel input | Stroke order + direction: 17.1% → 18.6% | `three_channel*.png`, `THREE_CHANNEL.md` |

---

## 1. Baselines vs. CNNs

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression on pixels (28×28) | 12.6% | |
| Small CNN | 15.1% | 40.6% |
| **Deep CNN** | **17.1%** | **43.7%** |

- The signal is real but weak: right about 1 in 6 times instead of 1 in 9.
- The model bets on a few regions: East Asia 40%, South Asia 31%, Eastern Europe 31%, North
  America 30%, but Western Europe 1.5%, Southeast Asia 1.7%, Latin America 2.1%.
- Most telling objects: power outlet 22.5%, snowman 21.6%; least: bicycle 13.0%.
- Going from 10 to 15 objects (1.56× the data) didn't help: 17.0% → 17.1%.

## 2. Small vs. deep CNN

- **Small:** 2 conv layers, 3.7M parameters (almost all in one dense layer). 15.1%; overfits after epoch 4.
- **Deep:** 4 conv + pool blocks, 0.45M parameters. **17.1%**; best epoch 9.
- Deeper is better *and* smaller: the small CNN's huge dense layer memorizes pixels.

## 3. Object recognition

The same kind of CNN tells *what* was drawn with **92.6%** accuracy (chance 6.7%). The pipeline
works; *who* drew it is the hard part. This model powers the app's "looks like" guess.

## 4. Partial drawings

A partial drawing is the first 25–100% of its points, re-scaled to fill the box (as in the app).

| Deep CNN trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| Complete drawings | 12.4% | 13.4% | **15.4%** | **17.1%** |
| Mixed 25/50/75/100% | **13.3%** | **14.3%** | 14.9% | 15.1% |

- More drawing → better guesses.
- Mixed training: +0.9 points at 25% and 50%, −2.0 points on finished drawings.
- "25% of the points" isn't exactly 25% of the ink (points aren't evenly spaced).

### 4b. One model per stage

| Trained on ↓ / tested on → | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **16.0%** | 14.2% | 12.9% | 11.8% |
| 50% only | 13.3% | **15.2%** | 14.3% | 13.2% |
| 75% only | 12.2% | 14.4% | **15.6%** | 14.7% |
| Complete | 12.4% | 13.4% | 15.4% | **17.1%** |
| Mixed | 13.3% | 14.3% | 14.9% | 15.1% |

- Each specialist is best at its own stage; at 25% it gets 16.0% vs. 12.4% for the normal model.
- The app can't know how far along a drawing is, so the mixed model is the practical live choice.

## 5. Pretrained ResNet-18

ImageNet weights; drawings inverted to black on white and repeated to 3 channels.

| Method | Accuracy | Top-3 |
|---|---|---|
| Deep CNN from scratch | 17.1% | 43.7% |
| ResNet-18 frozen + logistic regression | 17.0% | 42.7% |
| **ResNet-18 fine-tuned** (lr 1e-4) | **20.7%** | **49.7%** |

- Fine-tuning is +3.6 points over our CNN, better on every object. Best epoch 3, then it overfits.
- Frozen photo features already match our CNN and spread guesses over all 9 regions.
- Caveat: ResNet-18 is also a bigger network with batch norm, so not all of the gain is pretraining.

## 6. Several doodles per person

Quick, Draw! has no user IDs, so a simulated person is *k* drawings of different objects from
the same region. Region probabilities are multiplied across doodles; 20,000 people per point.

| Doodles | Deep CNN | Deep CNN, mixed | ResNet-18 |
|---|---|---|---|
| 1 | 17.4% | 15.1% | 20.9% |
| 6 | 26.9% | 20.0% | 39.0% |
| 10 | 32.0% | 21.5% | 48.1% |
| 15 | 37.5% | 23.3% | **55.1%** |

- Every extra doodle helps, and a better single-doodle model gains more.
- Caveat: each "person" is really several people from the same region.

**By region** (deep CNN, 1 → 6 doodles; `multi_doodle_by_region.png`, `multi_doodle_confusion.png`):
East Asia 41 → 63%, South Asia 31 → 42%, North America 31 → 42%, Middle East & Africa 6 → 22%,
Oceania 11 → 19%, Southeast Asia 2 → 14% (mostly called East Asia), Western Europe 2 → 9%,
Latin America 2 → 6%. Eastern Europe is the only drop (32 → 28%). Placed on the right continent
with 6 doodles: Asia 69% (starting point 33%), Americas 37%, Europe 31%.

## 7. Continent confidence

A continent's probability is the sum of its regions (Asia = South + East + Southeast Asia).
Starting points: Asia 33%, Europe 22%, Americas 22%, Middle East & Africa 11%, Oceania 11%.

| Doodles | Deep CNN | ResNet-18 |
|---|---|---|
| 1 | 35.2% | 38.2% |
| 6 | 44.7% | 53.6% |
| 15 | 53.9% | **66.0%** |

- Always guessing Asia gets 33.3%.
- **Calibration** (`continent_calibration.png`): accurate up to about 50%, a bit over-confident
  above. With 6 doodles, "75% sure" is right 70% of the time and "85% sure" 80%.

## 8. 3-channel input

Channels: ink, drawing order (early dim → late bright), stroke direction (each stroke dim → bright),
so the CNN can see e.g. which way a circle was drawn. Same deep CNN and settings.

| Deep CNN | 1 doodle | Top-3 | 6 doodles |
|---|---|---|---|
| 1 channel | 17.1% | 43.7% | 26.9% |
| **3 channels** | **18.6%** | **46.2%** | **29.8%** |

- Better at every drawing stage and on 11 of 15 objects (bicycle 13.0% → 18.2%).
- Big shifts by region: Middle East & Africa 6% → 27%, Eastern Europe 31% → 37%, Oceania 12% → 1%.
- In the raw strokes, 35% of East Asian face outlines are drawn clockwise vs. 11–14% in North
  America and Europe.

---

## Not done yet

- **Per-object vs. combined training** (proposal Part 3): e.g. power outlets only vs. the combined model.
- **ResNet-18 from random weights:** separates "pretraining helps" from "a bigger network helps".

## How to re-run everything

```bash
.venv/bin/python -m src.evaluate                        # 1-3 -> RESULTS.md
.venv/bin/python -m src.partial render                  # 4: partial drawings + mixed images
.venv/bin/python -m src.train --model deep --data mixed # 4: mixed model
.venv/bin/python -m src.partial evaluate                # 4 -> PARTIAL.md
.venv/bin/python -m src.train_f25                       # 4b (also train_f50, train_f75)
.venv/bin/python -m src.pretrained linear               # 5: frozen ResNet-18
.venv/bin/python -m src.pretrained finetune             # 5: fine-tuned ResNet-18
.venv/bin/python -m src.multi_doodle                    # 6
.venv/bin/python -m src.multi_doodle_regions            # 6, by region
.venv/bin/python -m src.continents                      # 7
.venv/bin/python -m src.train_3ch                       # 8: 3-channel images + model
.venv/bin/python -m src.evaluate_3ch                    # 8 -> THREE_CHANNEL.md
```
