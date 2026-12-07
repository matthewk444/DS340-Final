# Doodle Region CNN

DS 340 final project (Fall 2026) — Lauren Kang, Matthew Kim.

Can a CNN guess which region of the world someone is from by looking at how they doodle?
We use the [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset),
which tags every drawing with the artist's country.

The models predict one of 9 world regions. The drawing game turns that into a **continent**
guess over a round of 6 drawings: one doodle carries only a weak regional signal, but
combining several and grouping regions into continents gives a guess that is usable and
whose confidence is roughly honest (experiments 6 and 7 below).

## Status

- [x] **Part 1** — data: download, map countries to regions, balance, render, split
- [x] **Part 2** — train an initial CNN, compare with simple baselines
- [x] Drawing UI (simple version)
- [x] **Part 3a** — partial drawings: accuracy vs. % complete, complete-only vs. mixed training
- [ ] **Part 3b** — per-object vs. combined training
- [x] **Part 3a+** — one model per drawing stage (25 / 50 / 75% only)
- [x] **Bonus** — pretrained ResNet-18 (ImageNet) vs. our CNN
- [x] **Bonus** — several doodles per person (simulation)
- [ ] Paper, lightning talk, demo

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python -m src.download   # ~2 min, streams Quick Draw files, keeps a sample
.venv/bin/python -m src.prepare    # ~1 min, balance + render 64x64 images + splits
.venv/bin/python -m src.train      # train the CNN (Apple GPU if available)
.venv/bin/python -m src.evaluate   # test accuracy vs. baselines -> results/
```

## Drawing UI

```bash
.venv/bin/python -m uvicorn app.server:app --port 8340
```

Open http://localhost:8340. A round is **6 drawings** of anything you like (the models know
the 15 objects below). While you draw, it shows what the drawing looks like
(object CNN, like Quick, Draw!) and a **continent guess** that combines all your drawings so
far: the deep CNN's region probabilities are multiplied across drawings (as in experiment 6)
and added up into 5 continents (as in experiment 7), e.g. "62% sure you're from Asia
(starting point 33%)". A world map colors only the top continent, like a heat map: each
of its regions is darker the more likely it is (e.g. Asia with East Asia darkest), and a pin
sits on the most likely region. A dropdown shows how each continent's percentage
adds up from its regions. After the 6th drawing you get the final guess.

The canvas strokes go through the same preprocessing as the Quick, Draw! data
(`normalize` in `src/render.py`: shift to the top-left corner, scale to 0–255), then the
same `render` function used in training.

## Data

- **15 objects:** house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face,
  snowman, sun, hat, bicycle, teapot. (We started with the first 10 and added the last 5 on
  Dec 7; every model and experiment below was re-run on all 15.)
- **9 regions** (`src/regions.py`): North America, Latin America, Western Europe, Eastern Europe,
  Middle East & Africa, South Asia, East Asia, Southeast Asia, Oceania.
- Only drawings Quick Draw recognized as the right object are used.
- **Balanced:** for every object, each region contributes the same number of drawings
  (capped by the smallest region, usually South Asia). 191,970 drawings total.
- **Split:** 80 / 10 / 10 train / val / test, stratified by object and region.

## Model

Two CNNs in `src/model.py`, written the way we wrote CNNs in class (input: 64×64
grayscale image, output: 9 regions). All convs are 3×3 without padding, followed by
ReLU; pooling is 2×2 max pooling.

| Model | Layers | Params |
|---|---|---|
| `small` | the MNIST network from lecture: conv(32) → conv(64) → pool → fc(64) → dropout → fc | 3.7M |
| `deep` | 4 conv → pool blocks, doubling the feature maps (32, 64, 128, 256) → fc(64) → dropout → fc | 0.45M |

Training (`src/train.py`) follows the class loop: images normalized with the training
mean and std, `TensorDataset` + `DataLoader` (batch 64), Adam (lr 0.001) with
cross-entropy loss, training and validation loss and accuracy printed every epoch, early
stopping on validation loss (patience 3, max 15 epochs). The model with the lowest
validation loss is kept, and the training and validation loss curves are saved to
`results/loss_<model>_<target>.png`.

```bash
.venv/bin/python -m src.train --model small
.venv/bin/python -m src.train --model deep
```

A separate small CNN recognizes **what** is drawn (15 objects), used by the UI:

```bash
.venv/bin/python -m src.train --model small --target object
```

## Experiments

All results are **region accuracy** on the same test set: 19,197 drawings the models never
saw in training, balanced over the 9 regions.

- **Chance is 11.1%** (1 in 9). Top-3 (true region among the 3 best guesses) has chance 33.3%.
- **Noise is about ±0.3 points**, so differences under ~1 point can be luck.
- **Loss plots:** training loss (blue) vs. validation loss (orange) per epoch. If training loss
  keeps falling while validation loss rises, the model is memorizing (overfitting); early
  stopping keeps the epoch with the lowest validation loss.

A longer walkthrough is in [`experiments.md`](experiments.md).

### Summary

| # | Experiment | Main result |
|---|---|---|
| 1 | Baselines vs. CNNs | Deep CNN 17.1% vs. pixel baseline 12.6% and chance 11.1% |
| 2 | Small vs. deep CNN | Deep (0.45M params) beats small (3.7M): 17.1% vs. 15.1% |
| 3 | Object recognition | 92.6% at telling *what* was drawn (15 objects) |
| 4 | Partial drawings | Training on partial drawings helps early guesses: 13.3% vs. 12.4% at 25% complete |
| 4b | One model per stage | The model trained on a stage is best at that stage; 16.0% at 25% complete |
| 5 | Pretrained ResNet-18 | Fine-tuned ImageNet model is the best: **20.7%** (top-3 49.7%) |
| 6 | Several doodles per person | 15 doodles combined: up to **55.1%** |
| 7 | Continent confidence | "x% sure this person is Asian": continent right 54% with 6 doodles (ResNet), 66% with 15; percentages roughly honest |

### 1. Baselines vs. CNNs (Part 2)

**Question:** can a CNN guess the region better than simple methods?
We compare the CNNs with always guessing one region and with logistic regression on the raw
pixels (28×28).

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression on pixels | 12.6% | |
| Small CNN | 15.1% | 40.6% |
| **Deep CNN** | **17.1%** | **43.7%** |

<img src="results/confusion_matrix.png" width="560" alt="Deep CNN confusion matrix">

**What it means:** doodles do carry a region signal, but it's weak: right about 1 in 6 times
instead of 1 in 9. The confusion matrix (rows = true region, columns = guess) shows the model
mostly bets on four regions with distinctive styles: East Asia (40% correct), South Asia (31%),
Eastern Europe (31%) and North America (30%); together they get 83% of its guesses. It almost
never guesses Western Europe, Southeast Asia or Latin America (under 2% right each); those
drawings get spread over the four favorites.

**More data didn't help:** going from 10 to 15 objects (1.56× the drawings) moved the deep CNN
from 17.0% to 17.1%, within noise. The most telling objects are power outlet (22.5%) and the new
snowman (21.6%); the least telling is bicycle (13.0%).

Example drawings per region: [`results/samples.png`](results/samples.png).
Full tables (per region, per object): [`results/RESULTS.md`](results/RESULTS.md).

### 2. Small vs. deep CNN (variation)

**Question:** does a deeper network help? The small CNN is the MNIST network from lecture
(2 conv layers, 3.7M parameters, almost all in one dense layer); the deep CNN has 4 conv +
pool blocks (0.45M parameters).

| Small CNN | Deep CNN |
|---|---|
| <img src="results/loss_small_region.png" width="380" alt="Small CNN loss"> | <img src="results/loss_deep_region.png" width="380" alt="Deep CNN loss"> |

**What it means:** deeper is better (17.1% vs. 15.1%) *and* 8× smaller. The small CNN's huge
dense layer memorizes the training drawings: its validation loss starts rising after epoch 4.

### 3. Object recognition (extra)

The same kind of CNN, trained to say *what* was drawn (15 objects), gets **92.6%** (chance 6.7%).
So the drawings and pipeline are fine: recognizing *what* is drawn is easy, recognizing *who*
drew it is the hard part. This model powers the app's "looks like" guess.

### 4. Partial drawings (Part 3)

**Question:** how well can we guess while someone is still drawing, and does training on
unfinished drawings help? A partial drawing is the first 25 / 50 / 75 / 100% of its points in
drawing order, re-scaled to fill the box, as the app does while you draw.

<img src="results/partial_samples.png" width="300" alt="Example drawings at 25, 50, 75 and 100 percent">

We compare the deep CNN trained on complete drawings with one trained on **mixed** drawings
(each training drawing at a random 25/50/75/100%):

<img src="results/accuracy_vs_completeness.png" width="560" alt="Accuracy vs. how complete the drawing is">

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| Complete drawings only | 12.4% | 13.4% | **15.4%** | **17.1%** |
| Mixed partial + complete | **13.3%** | **14.3%** | 14.9% | 15.1% |

**What it means:** more drawing gives better guesses; the normal model is barely above chance
at 25%. Training on partial drawings helps early on (+0.9 points at 25% and 50%) but costs
2 points on finished drawings; the lines cross between 50% and 75%. Limitation: 25% of the points isn't exactly 25% of the ink,
because the stored points aren't evenly spaced.

Tables: [`results/PARTIAL.md`](results/PARTIAL.md).

```bash
.venv/bin/python -m src.partial render                  # partial test set + mixed training images
.venv/bin/python -m src.train --model deep --data mixed # deep CNN on mixed drawings
.venv/bin/python -m src.partial evaluate                # -> PARTIAL.md, accuracy_vs_completeness.png
```

### 4b. One model per drawing stage

**Question:** is one mixed model as good as a "specialist" trained only on drawings at one
stage? Three more deep CNNs, trained only on drawings 25%, 50% or 75% complete (same network
and settings; only the training images differ), each tested at every stage.

<img src="results/train_vs_test_fraction.png" width="600" alt="Every model tested at every stage">

**What it means:**
- The specialist is the best model at its own stage, in every column (bold).
- Early drawings carry more signal than the normal model shows: at 25% the 25% model gets
  16.0%, the normal model 12.4%.
- The mixed model is a compromise: never the best, never the worst, 0.7–2.7 points behind the
  specialist at each stage.
- The app can't know how far along a drawing is, so it can't pick "the right specialist";
  that makes the mixed model the practical choice for live guessing.

Table: [`results/FRACTION_MODELS.md`](results/FRACTION_MODELS.md).

```bash
.venv/bin/python -m src.train_f25   # also src.train_f50, src.train_f75 (shared code: src/fraction_models.py)
```

### 5. Pretrained model: ResNet-18 (transfer learning, bonus)

**Question:** no existing model predicts region from doodles, but many recognize objects.
Do features learned on millions of ImageNet photos help? We use ResNet-18 (torchvision weights),
with the drawings inverted to black ink on white, repeated to 3 channels and normalized like
ImageNet images. Two ways:
- **Frozen:** keep ResNet-18 as is, take its 512 features per drawing, fit a logistic regression.
- **Fine-tuned:** train all layers further on our drawings with a small learning rate (1e-4).

| Method | Pretrained on | Accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels | none | 12.6% | |
| Deep CNN from scratch (ours) | none | 17.1% | 43.7% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.0% | 42.7% |
| **ResNet-18 fine-tuned** | ImageNet photos | **20.7%** | **49.7%** |

<img src="results/loss_resnet18_finetuned.png" width="480" alt="ResNet-18 fine-tuning loss">

**What it means:**
- Fine-tuning gives the best model so far: +3.6 points over our CNN, better on every object
  (cup 14.1% → 22.0%, bus 14.8% → 20.9%, power outlet 22.5% → 26.6%).
- Even frozen photo features match our CNN, and they spread guesses over all 9 regions instead
  of a few favorites.
- The loss plot shows fast overfitting: best validation loss at epoch 3, after which training
  loss keeps dropping while validation loss rises. Early stopping keeps epoch 3.
- The model doesn't know geography; it learns which visual patterns tend to come from which
  region (likely e.g. outlet shapes, bread shapes, roofs, amount of detail; not verified).
- Caveat: ResNet-18 is also a bigger network with batch norm, so part of the gain may come
  from the architecture rather than the pretraining.

Tables: [`results/PRETRAINED.md`](results/PRETRAINED.md).

```bash
.venv/bin/python -m src.pretrained linear    # frozen ResNet-18 features + logistic regression
.venv/bin/python -m src.pretrained finetune  # fine-tune all layers (Adam, lr 1e-4, early stopping)
```

### 6. Several doodles per person (simulation)

**Question:** if we ask someone to draw several objects, does combining their doodles help?
Quick, Draw! doesn't say which drawings come from the same person, so we simulate people: for
a region, take test drawings of *k* different objects from that region and multiply the
model's region probabilities across them. 20,000 simulated people per point.

<img src="results/multi_doodle.png" width="560" alt="Accuracy vs. number of doodles per person">

| Doodles per person | Deep CNN | Deep CNN, mixed | ResNet-18 fine-tuned |
|---|---|---|---|
| 1 | 17.4% | 15.1% | 20.9% |
| 3 | 22.2% | 18.0% | 29.8% |
| 6 | 26.9% | 20.0% | 39.0% |
| 10 | 32.0% | 21.5% | 48.1% |
| 15 | 37.5% | 23.3% | **55.1%** |

**What it means:** every extra doodle helps, and the lines are still rising at 15. A better
single-doodle model gains more: the ResNet's lead grows from 3.5 points (1 doodle) to 18 points
(15 doodles). Caveat: each simulated "person" is really several people from the same region; a
real person's doodles could help more (consistent style) or less (repeated mistakes).

Table: [`results/MULTI_DOODLE.md`](results/MULTI_DOODLE.md).

```bash
.venv/bin/python -m src.multi_doodle
```

#### By region: who benefits from more doodles? (deep CNN)

The same simulation split by the person's true region, 1 vs. 6 doodles (5,000 simulated people
per region). "Right continent" = any region on the person's continent, e.g. any of the 3 Asian
regions for an Asian person.

<img src="results/multi_doodle_by_region.png" width="700" alt="Accuracy by region, 1 vs. 6 doodles">

| True region | 1 doodle | 6 doodles | Right continent (1 → 6) | Most common wrong guess (6 doodles) |
|---|---|---|---|---|
| North America | 30.6% | **41.7%** | Americas: 32% → 45% | Oceania (14%) |
| Latin America | 1.9% | **5.9%** | Americas: 23% → 29% | North America (23%) |
| Western Europe | 1.6% | **8.6%** | Europe: 27% → 24% | North America (21%) |
| Eastern Europe | 31.6% | **28.1%** | Europe: 33% → 38% | East Asia (13%) |
| Middle East & Africa | 6.0% | **21.6%** | Middle East & Africa: 6% → 22% | North America (19%) |
| South Asia | 31.0% | **41.8%** | Asia: 54% → 68% | East Asia (18%) |
| East Asia | 40.6% | **62.9%** | Asia: 60% → 81% | South Asia (11%) |
| Southeast Asia | 1.6% | **13.8%** | Asia: 47% → 59% | East Asia (30%) |
| Oceania | 11.4% | **19.1%** | Oceania: 11% → 19% | North America (25%) |

By continent: the share of each continent's people whose guessed region is on the right
continent (the dashed line is each continent's starting point, its share of the data):

<img src="results/multi_doodle_by_continent.png" width="640" alt="Right continent by continent, 1 vs. 6 doodles">

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 54% | **69%** |
| Europe | 22% | 30% | **31%** |
| Americas | 22% | 27% | **37%** |
| Middle East & Africa | 11% | 6% | **22%** |
| Oceania | 11% | 11% | **19%** |

- **Asia stands out:** 69% of Asian people are placed in Asia with 6 doodles, against a 33%
  starting point. The Americas are next (37% vs. 22%).
- **Europe barely moves** (30% → 31% vs. 22%): Western Europe is rarely guessed, and Eastern
  European people are pulled toward East Asia and Oceania.
- **Middle East & Africa starts below its starting point** (6% vs. 11%), since the model rarely
  guesses it; 6 doodles lift it to 22%. Oceania goes from 11% to 19%.

<img src="results/multi_doodle_confusion.png" width="560" alt="Where the guesses go with 6 doodles">

**What it means:**
- **East Asia improves the most.** With 6 doodles the model names the exact region for 63% of
  East Asian people (chance 11.1%); South Asia and North America reach 42%.
- **Southeast Asia stays hard.** The model rarely predicts it. With 6 doodles, Southeast Asian
  people are mostly labeled East Asia (30%) or South Asia (15%): the model sees "Asian" but not
  "Southeast Asian".
- **At the level of "Asia" as a whole**, 6 doodles from an Asian person are put somewhere in Asia
  59–81% of the time (the starting point is 33%: 3 of the 9 regions are Asian). The model was
  never trained on "Asia"; it only knows the 9 regions.
- **Other regions:** Middle East & Africa 6% → 22%, Oceania 11% → 19%. Latin America (6%) and
  Western Europe (9%) stay low and are mostly mistaken for North America.
- **Eastern Europe is the only region that gets worse** (32% → 28%): its people get pulled
  toward East Asia and Oceania (13% each). More doodles mostly strengthen what a single doodle
  already gets right; they can't fix a region the model rarely picks.

Table: [`results/MULTI_DOODLE_REGIONS.md`](results/MULTI_DOODLE_REGIONS.md).

```bash
.venv/bin/python -m src.multi_doodle_regions
```

### 7. Continent confidence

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

<img src="results/continent_accuracy.png" width="560" alt="Continent accuracy vs. number of doodles">

**Continent accuracy** (most likely continent is right; always guessing Asia = 33.3%):

| Doodles | Deep CNN | ResNet-18 fine-tuned |
|---|---|---|
| 1 | 35.2% | 38.2% |
| 3 | 40.6% | 45.7% |
| 6 | 44.7% | 53.6% |
| 10 | 49.5% | 60.0% |
| 15 | 53.9% | **66.0%** |

**How sure the model is of each person's true continent** (deep CNN, average probability):

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 38% | **54%** |
| Americas | 22% | 23% | 28% |
| Europe | 22% | 23% | 27% |
| Middle East & Africa | 11% | 12% | 15% |
| Oceania | 11% | 12% | 15% |

**Example** (deep CNN, one simulated person from South Asia): with 1 doodle the model says 42%
Asia (starting point 33%), most likely region East Asia; with 6 doodles it says **50% Asia**.

<img src="results/continent_calibration.png" width="440" alt="Calibration: model said vs. actually right">

**Can the percentages be trusted?** Mostly. The calibration chart groups every "x% sure"
statement and checks how often it was right. Up to 50% both lines sit on the diagonal (says 34%,
right 34%). Above that the model is a bit over-confident: with 6 doodles, when it says about
75% the person is from that continent about 70% of the time (and 65% → 59%). So "x% sure this
person is Asian" is roughly honest, slightly optimistic at the high end.

**What it means:**
- Continent-level guesses are much more usable than exact regions: with the ResNet, the
  continent is right 54% of the time with 6 doodles and 66% with 15.
- Asian people get by far the clearest boost (54% average confidence in Asia with 6 doodles vs.
  a 33% starting point); the other continents gain only 4–6 points.
- Caveat as in experiment 6: each simulated "person" is several people from the same region.

Tables: [`results/CONTINENTS.md`](results/CONTINENTS.md).

```bash
.venv/bin/python -m src.continents
```

### Not done yet

- **Per-object vs. combined training** (proposal Part 3): e.g. a model trained on power outlets
  only, compared with the combined model on power outlets.
- **ResNet-18 from random weights:** would separate "pretraining helps" from "a bigger network helps".

## Files

| File | What it does |
|---|---|
| `src/config.py` | Objects (15), sample sizes, paths |
| `src/regions.py` | Country code → region |
| `src/download.py` | Stream NDJSON, reservoir-sample per region |
| `src/render.py` | Strokes → 64×64 image (single source of truth) |
| `src/prepare.py` | Balance, render, split, sample grid |
| `src/data.py` | Tensors, normalization, DataLoaders |
| `src/model.py` | CNN |
| `src/train.py` | Training loop |
| `src/evaluate.py` | Baselines, test metrics, confusion matrix |
| `src/partial.py` | Partial drawings: render them, accuracy vs. % complete |
| `src/fraction_models.py` | One model per stage: images, training, testing at every stage |
| `src/train_f25.py`, `train_f50.py`, `train_f75.py` | Train the 25% / 50% / 75% models |
| `src/pretrained.py` | Pretrained ResNet-18: frozen features + logistic regression, fine-tuning |
| `src/multi_doodle.py` | Simulation: combine several doodles per person |
| `src/multi_doodle_regions.py` | The same simulation, split by region (1 vs. 6 doodles) |
| `src/continents.py` | Continent confidence: region probabilities summed per continent, calibration |
| `app/server.py` | FastAPI: page, `/predict`, `/metrics` (region, continent and object names) |
| `app/index.html` | The game: a round of 6 drawings, continent guess, map with a pin, region breakdown (plain HTML/CSS/JS) |
| `app/make_map.py` | Builds `app/map.svg` once: Natural Earth countries grouped into our continents |

## Code sources

- Data format and URLs: Quick, Draw! dataset documentation.
- Reference project: [google_sketcher](https://github.com/elleryqueenhomels/google_sketcher).
- Pretrained ResNet-18 ImageNet weights from torchvision (`resnet18(weights="DEFAULT")`).
- Map country shapes: [Natural Earth](https://www.naturalearthdata.com/) 1:110m countries (public domain).
- Claude (Anthropic) helped write the pipeline and training code; we reviewed and
  will document our own changes here as the project continues.
