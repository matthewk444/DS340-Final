# Experiments

What we tested, where the results are, and what they mean. All numbers are on the same
**test set**: 12,276 drawings the models never saw during training, with the same number of
drawings from each of the 9 regions.

## How to read the numbers

- **Chance = 11.1%.** With 9 balanced regions, random guessing is right 1 time in 9.
  Every accuracy should be compared to this.
- **Top-3:** how often the true region is among the model's 3 best guesses. Chance is 33.3%.
- **Noise: about ±0.3 points.** With 12,276 test drawings, differences under ~1 point can be
  luck. Differences of 2+ points are real.
- **Loss plots (`loss_*.png`):** training loss (blue) and validation loss (orange) per epoch.
  When training loss keeps going down but validation loss goes up, the model is memorizing
  the training drawings (overfitting). Early stopping keeps the epoch with the lowest
  validation loss.
- **Training logs (`train_*.log`):** the same information as text, per epoch: training and
  validation loss and accuracy, and where early stopping kicked in.

All files below are in `results/`.

## Overview

| # | Experiment | Question | Main file | Status |
|---|---|---|---|---|
| 1 | Baselines vs. CNNs | Can a CNN beat simple methods? | `RESULTS.md` | Done |
| 2 | Small vs. deep CNN | Does a deeper network help? | `RESULTS.md` | Done |
| 3 | Object recognition | Can our CNN tell *what* was drawn? | `RESULTS.md` | Done |
| 4 | Partial drawings | How early can we guess, and does training on partial drawings help? | `accuracy_vs_completeness.png` | Done |
| 4b | One model per stage | Is one mixed model as good as a specialist for each stage? | `train_vs_test_fraction.png` | Done |
| 5 | Pretrained model | Does a model pretrained on photos do better than ours? | `PRETRAINED.md` | Done |
| 6 | Several doodles per person | Does asking for more doodles improve the guess? | `multi_doodle.png` | Done |
| 7 | Continent confidence | Can the model say "x% sure this person is Asian", and can it be trusted? | `continent_calibration.png` | Done |
| 8 | Per-object vs. combined | Is one model per object better than one for all? | | Not started |

## The models

Each model is trained on its own; none of them uses another.

| Model | Predicts | Purpose | Checkpoint | Used in |
|---|---|---|---|---|
| Small CNN | region | The simple version (the MNIST-style network from class), to compare against a deeper one | `cnn_small.pt` | experiment 2 |
| Deep CNN | region | Our main region model, trained from scratch on complete drawings | `cnn_deep.pt` | experiments 1, 2, 4, and the app's region guess |
| Deep CNN, mixed training | region | Same network, trained on partial + complete drawings, to see if that helps guess while someone is still drawing | `cnn_deep_mixed.pt` | experiment 4 |
| Deep CNN, 25% / 50% / 75% only | region | Same network, each trained only on drawings at one stage ("specialists"), to compare with the mixed model | `cnn_deep_f25.pt`, `cnn_deep_f50.pt`, `cnn_deep_f75.pt` | experiment 4b |
| Small CNN, object | what is drawn | Says *what* the drawing is (house, cup, ...); shows the pipeline works and powers the app's "looks like" guess | `cnn_small_object.pt` | experiment 3, and the app |
| ResNet-18 fine-tuned | region | A model pretrained on ImageNet photos, then trained on our drawings, to compare transfer learning with training from scratch | `resnet18_finetuned.pt` (not in git, 45 MB) | experiment 5 (not in the app) |

---

## 1. Baselines vs. CNNs (proposal Part 2)

**Question:** can a CNN guess the region better than simple methods?

**What we did:** trained CNNs on complete drawings and compared them with two baselines:
always guessing the same region, and logistic regression on the raw pixels (28×28).

**Look at:**
- `RESULTS.md`: all tables (overall, per region, per object)
- `confusion_matrix.png`: for each true region (row), where the deep CNN's guesses go (columns)
- `samples.png`: 8 example drawings per region
- `evaluate.log`: output of the evaluation run

**Results:**

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression on pixels | 13.7% | |
| Small CNN | 15.5% | 41.0% |
| **Deep CNN** | **17.0%** | **44.3%** |

**What it means:** there *is* a region signal in doodles, but it's weak. The deep CNN is
right about 1 in 6 times instead of 1 in 9. It's uneven across regions: North America 38%,
East Asia 34%, South Asia 32%, Eastern Europe 29%, but Western Europe 0.3% and Southeast Asia
1.5%. The model mostly bets on a few regions with distinctive styles. The confusion matrix
shows where the other guesses go.

## 2. Small vs. deep CNN (proposal variation)

**Question:** does a deeper network do better?

**What we did:**
- **Small CNN:** 2 conv layers, 3.7M parameters, almost all of them in one big dense layer.
- **Deep CNN:** 4 conv + pool blocks, 0.45M parameters.

Both are trained the same way: Adam, early stopping with patience 3.

**Look at:**
- `loss_small_region.png`, `loss_deep_region.png`
- `train_small.log` (stopped after 6 epochs), `train_deep.log` (stopped after 9 epochs)

**Results:** small 15.5%, deep 17.0% (top-3: 41.0% vs. 44.3%).

**What it means:** deeper is better *and* 8× smaller. The small CNN's huge dense layer
memorizes the training drawings: its validation loss starts rising around epoch 4. The deep
CNN learns more general features.

## 3. Object recognition (extra)

**Question:** can the same kind of CNN tell *what* was drawn (10 objects)?

**Look at:** `loss_small_object.png`, `train_small_object.log`, bottom of `RESULTS.md`.

**Results:** 93.0% test accuracy (chance 10%).

**What it means:** the drawings and pipeline are fine. Recognizing *what* is drawn is easy;
recognizing *who* drew it is the hard part. This model powers the "looks like" guess in the app.

## 4. Partial drawings (proposal Part 3)

**Question:** how well can we guess while someone is still drawing? And does training on
unfinished drawings help?

**What we did:**
- A partial drawing is the first 25 / 50 / 75 / 100% of its points, in drawing order,
  re-scaled to fill the box. The app does the same while you draw.
- We compared two deep CNNs:
  - **trained on complete drawings only** (the normal one)
  - **trained on mixed drawings:** each training drawing at a random 25/50/75/100%

**Look at:**
- `accuracy_vs_completeness.png`: **the main figure for the paper**
- `partial_samples.png`: example drawings at each fraction (checks the cutting looks right)
- `PARTIAL.md` (tables), `partial.json` (all numbers, also per region and per object)
- `loss_deep_region_mixed.png`, `train_deep_mixed.log`: the mixed model's training

**Results** (accuracy, top-3 in brackets):

| Trained on | 25% done | 50% | 75% | 100% |
|---|---|---|---|---|
| Complete drawings only | 12.1% (35.9%) | 13.7% (38.4%) | 15.0% (41.6%) | **17.0%** (44.3%) |
| Mixed partial + complete | **14.1%** (38.8%) | **15.8%** (40.8%) | **16.1%** (42.1%) | 15.7% (41.5%) |

**What it means:**
- More drawing → better guesses. The normal model is barely above chance at 25% and climbs
  steadily to 17% at 100%.
- Training on partial drawings helps while drawing: +2 points at 25% and 50%.
- It costs a little on finished drawings (−1.3 points), probably because only a quarter of
  its training drawings were complete. The two lines cross between 75% and 100%.
- For a live demo, the mixed model is the better fit.
- Limitation: "25% of the points" isn't exactly 25% of the ink, because the stored points
  aren't evenly spaced.

## 4b. One model per stage (proposal Part 3, extension)

**Question:** is one mixed model as good as a "specialist" trained only on drawings at
that stage?

**What we did:** three more deep CNNs, each trained only on drawings that are 25%, 50% or 75%
complete. The 100% specialist is the normal model. Same network and settings as all the other
deep CNNs, so only the training images differ. Each model is tested at all 4 stages.

- Code: one file per model, `src/train_f25.py`, `src/train_f50.py`, `src/train_f75.py`,
  sharing `src/fraction_models.py`.

**Look at:**
- `train_vs_test_fraction.png`: the grid. Rows = trained on, columns = tested on,
  darker = more accurate, bold = a model tested at its own stage.
- `FRACTION_MODELS.md` (table with top-3), `fraction_models.json` (all numbers)
- `loss_deep_region_f25.png` etc., `train_deep_f25.log` etc.: each model's training

**Results** (accuracy; bold = tested at its own stage):

| Trained on ↓ / tested on → | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **15.4%** | 14.0% | 12.9% | 12.9% |
| 50% only | 13.8% | **16.3%** | 16.2% | 15.0% |
| 75% only | 12.5% | 15.3% | **17.0%** | 16.7% |
| 100% only (complete) | 12.1% | 13.7% | 15.0% | **17.0%** |
| mixed 25/50/75/100% | 14.1% | 15.8% | 16.1% | 15.7% |

**What it means:**
- **The specialist wins at its own stage, in every column.** The bold numbers are the best in
  each column.
- **Early guesses can be much better than we thought.** At 25% the 25% specialist gets 15.4%,
  against 12.1% for the normal model. The early drawing does carry region information; the
  normal model just never learned to read it.
- **The mixed model is a compromise:** never the best, never the worst. It's 0.5 to 1.3 points
  behind the specialist at each stage (at 50% the gap is within noise).
- **Specialists don't transfer well to stages far from their own.** The 25% model is only
  12.9% on finished drawings; the complete model is only 12.1% at 25%.
- **The 75% model is a strong all-rounder** for 50–100% (15.3 / 17.0 / 16.7%).
- **For the app:** the app doesn't know how far along a drawing is (it doesn't know when you'll
  stop), so it can't simply pick "the right specialist". That's why the mixed model is the
  practical choice for live guessing, even though specialists are better in the lab.

## 5. Pretrained model (bonus, transfer learning)

**Question:** no existing model predicts region from doodles. Does a model pretrained on
millions of photos (ImageNet) give better features than our CNN trained from scratch?

**What we did:** ResNet-18 with ImageNet weights. The doodle is turned into black ink on white,
copied to 3 color channels and normalized the way ImageNet images are. Two ways to use it:
- **Frozen:** keep ResNet-18 exactly as it is, take its 512 features per drawing, and fit a
  logistic regression on them.
- **Fine-tuned:** train all ResNet-18 layers further on our drawings, with a small learning
  rate (1e-4) so the pretrained weights are adjusted, not overwritten.

**Look at:**
- `PRETRAINED.md`: tables (overall and per region)
- `pretrained.json`: all numbers, also per object
- `loss_resnet18_finetuned.png`, `train_resnet18_finetuned.log`: fine-tuning run

**Results:**

| Method | Pretrained on | Accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels | none | 13.7% | |
| Deep CNN from scratch (ours) | none | 17.0% | 44.3% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.5% | 43.8% |
| **ResNet-18 fine-tuned** | ImageNet photos | **21.7%** | **50.7%** |

**What it means:**
- **Fine-tuning is the best model so far:** +4.7 points over our CNN, far beyond noise.
  It's better on every object, from mailbox (14.4% → 18.0%) to power outlet (20.9% → 28.3%).
- **Even frozen photo features match our CNN**, and they spread guesses over all 9 regions
  (8–34% each) instead of a few favorites.
- **The loss plot shows fast overfitting:** best validation loss at epoch 3; by epoch 6
  training accuracy is 50% while validation stays near 20%. Early stopping keeps epoch 3.
- **How it guesses:** it doesn't know geography. It learns which visual patterns tend to
  come from which region. Likely examples: outlet shapes (US two slits, Europe two round
  holes, UK three pins), bread shapes (baguette vs. loaf), house roofs, how much detail
  people add. These are educated guesses; we haven't checked what it looks at.
- **Caveat:** ResNet-18 is also a bigger network than ours (with batch norm), so part of the
  gain may come from the architecture rather than the ImageNet pretraining. See "Not done yet".
- The app does not use the ResNet yet.

## 6. Several doodles per person (simulation)

**Question:** if we ask someone to draw several objects, does combining their doodles give a
better region guess than one doodle?

**What we did:** Quick, Draw! doesn't say which drawings come from the same person, so we
simulate people. For a region, take *k* test drawings of *k* different objects from that
region and treat them as one person's doodles. Each model gives 9 region probabilities per
doodle; we **multiply** them across the doodles and pick the most likely region. Doodle 1
might lean slightly wrong, but if the true region is fairly likely in every doodle, it wins
after multiplying. 20,000 simulated people per number of doodles (noise about ±0.3 points);
every model is tested on the same simulated people. No training needed.

- Code: `src/multi_doodle.py`. Runs in about 30 seconds.

**Look at:**
- `multi_doodle.png`: accuracy vs. number of doodles, one line per model
- `MULTI_DOODLE.md` (full table, 1–10 doodles, with top-3), `multi_doodle.json`

**Results** (region accuracy, chance 11.1%):

| Doodles per person | Deep CNN | Deep CNN, mixed | ResNet-18 fine-tuned |
|---|---|---|---|
| 1 | 16.6% | 15.3% | 21.9% |
| 2 | 20.2% | 17.8% | 27.0% |
| 3 | 22.6% | 19.8% | 31.3% |
| 5 | 27.5% | 22.9% | 38.3% |
| 10 | 34.7% | 29.6% | **50.8%** |

**What it means:**
- **Yes, more doodles help, a lot.** Every extra doodle raises accuracy, and the lines are
  still rising at 10. With the fine-tuned ResNet, 10 doodles reach 50.8% (top-3 81%), against
  21.9% for one doodle.
- **A better single-doodle model gains more from extra doodles.** The ResNet line climbs
  fastest; the gap to our deep CNN grows from 5 points (1 doodle) to 16 points (10 doodles).
- **Even 3 doodles help clearly:** deep CNN 16.6% → 22.6%, ResNet 21.9% → 31.3%.
- **The mixed model is lowest here** because these are complete drawings (it's 1.3 points
  behind on complete drawings, see experiment 4), and the gap grows as doodles add up.
- **Sanity check:** with 1 doodle, each model matches its normal test accuracy within noise
  (deep 16.6% vs. 17.0%, ResNet 21.9% vs. 21.7%).
- **Caveat:** each "person" is really several people from the same region. A real person's
  doodles share their style, which could help more than this, or repeat the same mistakes,
  which would help less. Multiplying also assumes each doodle is a separate clue.
- **Demo idea:** ask the user for 3–5 objects and show the combined guess sharpening.

### 6b. By region: who benefits from more doodles? (deep CNN)

Same simulation, split by the person's true region: 1 vs. 6 doodles, 5,000 simulated people
per region. "Right continent" = the guess is any region on the person's continent
(e.g. any of the 3 Asian regions for an Asian person).

- Code: `src/multi_doodle_regions.py`. Runs in about 20 seconds.

**Look at:**
- `multi_doodle_by_region.png`: exact-region accuracy per region, 1 vs. 6 doodles (bars),
  with the chance line
- `multi_doodle_by_continent.png`: the same per continent: how often the guess lands on the
  person's continent, with each continent's starting point as a dashed line
- `multi_doodle_confusion.png`: where the guesses go with 6 doodles (rows = true region,
  columns = guess). The dark diagonal = right; the empty Western Europe column = never guessed.
- `MULTI_DOODLE_REGIONS.md` (table), `multi_doodle_regions.json` (both matrices)

**Results:**

| True region | 1 doodle | 6 doodles | Right continent (1 → 6) | Most common wrong guess (6 doodles) |
|---|---|---|---|---|
| North America | 38.2% | **55.1%** | Americas: 43% → 63% | Middle East & Africa (9%) |
| Latin America | 5.4% | **16.8%** | Americas: 35% → 44% | North America (27%) |
| Western Europe | 0.3% | **0.1%** | Europe: 23% → 21% | North America (32%) |
| Eastern Europe | 29.1% | **41.9%** | Europe: 29% → 42% | North America (16%) |
| Middle East & Africa | 6.3% | **21.0%** | Middle East & Africa: 6% → 21% | South Asia (25%) |
| South Asia | 31.7% | **56.9%** | Asia: 54% → 74% | East Asia (12%) |
| East Asia | 33.0% | **46.1%** | Asia: 56% → 78% | South Asia (25%) |
| Southeast Asia | 1.5% | **11.3%** | Asia: 48% → 62% | South Asia (31%) |
| Oceania | 5.6% | **9.5%** | Oceania: 6% → 10% | North America (34%) |

**What it means:**
- **South Asia and East Asia improve a lot.** With 6 doodles the model names the exact region
  for 57% of South Asian people and 46% of East Asian people (chance 11.1%).
- **Southeast Asia stays hard.** The model barely ever predicts it. With 6 doodles, Southeast
  Asian people are mostly labeled South Asia (31%) or East Asia (20%): the model sees "Asian"
  but not "Southeast Asian".
- **At the level of "Asia" as a whole**, 6 doodles from an Asian person are put somewhere in Asia
  62–78% of the time (the starting point is 33%: 3 of the 9 regions are Asian). The model was
  never trained on "Asia"; it only knows the 9 regions.
- **Other regions:** North America 38% → 55%, Eastern Europe 29% → 42%, Middle East & Africa
  6% → 21%. Latin America and Oceania are mostly mistaken for North America.
- **Western Europe stays at 0%**, because the model never guesses it (the empty column in the
  matrix). More doodles can't fix a region the model never picks: they only strengthen what a
  single doodle already gets a little right.

By continent: the share of each continent's people whose guessed region is on the right
continent (the dashed line is each continent's starting point, its share of the data):

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 53% | **71%** |
| Europe | 22% | 26% | **31%** |
| Americas | 22% | 39% | **53%** |
| Middle East & Africa | 11% | 6% | **21%** |
| Oceania | 11% | 6% | **10%** |

- **Asia stands out:** 71% of Asian people are placed in Asia with 6 doodles, against a 33%
  starting point. The Americas are next (53% vs. 22%).
- **Europe barely moves** (26% → 31% vs. 22%), because Western Europe is never guessed.
- **Middle East & Africa and Oceania start below their starting point**, since the model rarely
  guesses them; 6 doodles lift Middle East & Africa to 21%, but Oceania stays at 10%.

## 7. Continent confidence

- Code: `src/continents.py`. Runs in about 20 seconds.

**Look at:**
- `continent_accuracy.png`: continent accuracy vs. number of doodles, deep CNN and ResNet
- `continent_calibration.png`: "model said x% sure" vs. "actually right", 1 and 6 doodles
- `CONTINENTS.md` (all tables, calibration bins), `continents.json`

**Question:** can the model say "x% sure this person is from Asia", and can that percentage
be trusted?

**What we did:** the 9 regions don't overlap, so a continent's probability is the sum of its
regions' probabilities: P(Asia) = P(South Asia) + P(East Asia) + P(Southeast Asia). For several
doodles we combine at the region level first (as in experiment 6), then add up. Same simulated
people as experiment 6 (20,000 per row).

| Continent | Regions | Starting point (share of the data) |
|---|---|---|
| Asia | South, East, Southeast Asia | 33.3% |
| Europe | Western, Eastern Europe | 22.2% |
| Americas | North, Latin America | 22.2% |
| Middle East & Africa | Middle East & Africa | 11.1% |
| Oceania | Oceania | 11.1% |

The starting point matters: a model that knows nothing already says "33% Asia", so a
continent percentage only means something next to it. Caveats: Middle East & Africa can't be
split (one region from the start), and Eastern Europe includes Central Asia and the Caucasus.

**Continent accuracy** (most likely continent is right; always guessing Asia = 33.3%):

| Doodles | Deep CNN | ResNet-18 fine-tuned |
|---|---|---|
| 1 | 36.2% | 39.3% |
| 3 | 41.5% | 47.4% |
| 6 | 46.7% | 55.3% |
| 10 | 52.4% | **63.8%** |

**How sure the model is of each person's true continent** (deep CNN, average probability):

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 38% | **55%** |
| Americas | 22% | 24% | 33% |
| Europe | 22% | 23% | 26% |
| Middle East & Africa | 11% | 12% | 16% |
| Oceania | 11% | 12% | 13% |

**Example** (deep CNN, one simulated person from South Asia): with 1 doodle the model says 35%
Americas (wrong); with 6 doodles it says **67% Asia** (starting point 33%), most likely region
South Asia (49%).

**Can the percentages be trusted?** Yes. The calibration chart groups every "x% sure"
statement and checks how often it was right. Both lines follow the diagonal: when the model
says about 75%, the person really is from that continent about 75% of the time, for 1 doodle and
for 6. With 6 doodles it's very slightly over-confident in the middle (says 55%, right 52%), so
statements like "67% sure this person is Asian" are honest.

**What it means:**
- Continent-level guesses are much more usable than exact regions: with the ResNet and 10
  doodles, the continent is right 64% of the time.
- Asian people get by far the clearest boost (55% average confidence in Asia with 6 doodles vs.
  a 33% starting point); Europe and Oceania barely move, because the model rarely guesses
  Western Europe and Oceania.
- Caveat as in experiment 6: each simulated "person" is several people from the same region.

## Not done yet

| Experiment | Why | Effort |
|---|---|---|
| Per-object vs. combined training (proposal Part 3) | Proposal item. E.g. a model trained on power outlets only, compared with the combined model on power outlets | ~10 min training |
| ResNet-18 from random weights | Separates "pretraining helps" from "a bigger network helps" | one ~15 min run |
| Grad-CAM pictures | Show which part of a drawing the model looks at (e.g. the outlet holes) | small script |
| BEiT sketch model | A model pretrained on Quick Draw sketches instead of photos | larger; only if time |

## How to re-run everything

```bash
.venv/bin/python -m src.evaluate                        # experiments 1-3 -> RESULTS.md
.venv/bin/python -m src.partial render                  # experiment 4: make partial drawings
.venv/bin/python -m src.train --model deep --data mixed # experiment 4: mixed model
.venv/bin/python -m src.partial evaluate                # experiment 4 -> PARTIAL.md + chart
.venv/bin/python -m src.train_f25                       # experiment 4b: 25% model (also f50, f75)
.venv/bin/python -m src.pretrained linear               # experiment 5: frozen ResNet-18
.venv/bin/python -m src.pretrained finetune             # experiment 5: fine-tuned ResNet-18
.venv/bin/python -m src.multi_doodle                    # experiment 6: several doodles per person
.venv/bin/python -m src.multi_doodle_regions            # experiment 6b: the same, by region
.venv/bin/python -m src.continents                      # experiment 7: continent confidence
```
