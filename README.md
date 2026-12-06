# Doodle Region CNN

DS 340 final project (Fall 2026) — Lauren Kang, Matthew Kim.

Can a CNN guess which region of the world someone is from by looking at how they doodle?
We use the [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset),
which tags every drawing with the artist's country.

The models predict one of 9 world regions. The drawing game turns that into a **continent**
guess over a round of 6 drawings: one doodle carries only a weak regional signal, but
combining several and grouping regions into continents gives a guess that is usable and
whose confidence can be trusted (experiments 6 and 7 below).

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
the 10 objects above). While you draw, it shows what the drawing looks like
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

- **10 objects:** house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face.
- **9 regions** (`src/regions.py`): North America, Latin America, Western Europe, Eastern Europe,
  Middle East & Africa, South Asia, East Asia, Southeast Asia, Oceania.
- Only drawings Quick Draw recognized as the right object are used.
- **Balanced:** for every object, each region contributes the same number of drawings
  (capped by the smallest region, usually South Asia). 122,760 drawings total.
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

A separate small CNN recognizes **what** is drawn (10 objects), used by the UI:

```bash
.venv/bin/python -m src.train --model small --target object
```

## Experiments

All results are **region accuracy** on the same test set: 12,276 drawings the models never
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
| 1 | Baselines vs. CNNs | Deep CNN 17.0% vs. pixel baseline 13.7% and chance 11.1% |
| 2 | Small vs. deep CNN | Deep (0.45M params) beats small (3.7M): 17.0% vs. 15.5% |
| 3 | Object recognition | 93.0% at telling *what* was drawn |
| 4 | Partial drawings | Training on partial drawings helps early guesses: 14.1% vs. 12.1% at 25% complete |
| 4b | One model per stage | The model trained on a stage is best at that stage; 15.4% at 25% complete |
| 5 | Pretrained ResNet-18 | Fine-tuned ImageNet model is the best: **21.7%** (top-3 50.7%) |
| 6 | Several doodles per person | 10 doodles combined: up to **50.8%** |
| 7 | Continent confidence | "67% sure this person is Asian": continent right 64% with 10 doodles; percentages are trustworthy |

### 1. Baselines vs. CNNs (Part 2)

**Question:** can a CNN guess the region better than simple methods?
We compare the CNNs with always guessing one region and with logistic regression on the raw
pixels (28×28).

| Method | Accuracy | Top-3 |
|---|---|---|
| Always guess one region | 11.1% | |
| Logistic regression on pixels | 13.7% | |
| Small CNN | 15.5% | 41.0% |
| **Deep CNN** | **17.0%** | **44.3%** |

<img src="results/confusion_matrix.png" width="560" alt="Deep CNN confusion matrix">

**What it means:** doodles do carry a region signal, but it's weak: right about 1 in 6 times
instead of 1 in 9. The confusion matrix (rows = true region, columns = guess) shows the model
mostly bets on four regions with distinctive styles: North America (38% correct), East Asia
(34%), South Asia (32%) and Eastern Europe (29%). It never guesses Western Europe and almost
never Southeast Asia; those drawings get spread over the four favorites.

Example drawings per region: [`results/samples.png`](results/samples.png).
Full tables (per region, per object): [`results/RESULTS.md`](results/RESULTS.md).

### 2. Small vs. deep CNN (variation)

**Question:** does a deeper network help? The small CNN is the MNIST network from lecture
(2 conv layers, 3.7M parameters, almost all in one dense layer); the deep CNN has 4 conv +
pool blocks (0.45M parameters).

| Small CNN | Deep CNN |
|---|---|
| <img src="results/loss_small_region.png" width="380" alt="Small CNN loss"> | <img src="results/loss_deep_region.png" width="380" alt="Deep CNN loss"> |

**What it means:** deeper is better (17.0% vs. 15.5%) *and* 8× smaller. The small CNN's huge
dense layer memorizes the training drawings: its validation loss starts rising around epoch 4.

### 3. Object recognition (extra)

The same kind of CNN, trained to say *what* was drawn (10 objects), gets **93.0%** (chance 10%).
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
| Complete drawings only | 12.1% | 13.7% | 15.0% | **17.0%** |
| Mixed partial + complete | **14.1%** | **15.8%** | **16.1%** | 15.7% |

**What it means:** more drawing gives better guesses; the normal model is barely above chance
at 25%. Training on partial drawings helps while drawing (+2 points at 25% and 50%) but costs
1.3 points on finished drawings. Limitation: 25% of the points isn't exactly 25% of the ink,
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
  15.4%, the normal model 12.1%.
- The mixed model is a compromise: never the best, never the worst, 0.5–1.3 points behind the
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
| Logistic regression on pixels | none | 13.7% | |
| Deep CNN from scratch (ours) | none | 17.0% | 44.3% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.5% | 43.8% |
| **ResNet-18 fine-tuned** | ImageNet photos | **21.7%** | **50.7%** |

<img src="results/loss_resnet18_finetuned.png" width="480" alt="ResNet-18 fine-tuning loss">

**What it means:**
- Fine-tuning gives the best model so far: +4.7 points over our CNN, better on every object
  (power outlet 20.9% → 28.3%, bread 15.6% → 23.6%).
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
| 1 | 16.6% | 15.3% | 21.9% |
| 3 | 22.6% | 19.8% | 31.3% |
| 5 | 27.5% | 22.9% | 38.3% |
| 10 | 34.7% | 29.6% | **50.8%** |

**What it means:** every extra doodle helps, and the lines are still rising at 10. A better
single-doodle model gains more: the ResNet's lead grows from 5 points (1 doodle) to 16 points
(10 doodles). Caveat: each simulated "person" is really several people from the same region; a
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
| North America | 38.2% | **55.1%** | Americas: 43% → 63% | Middle East & Africa (9%) |
| Latin America | 5.4% | **16.8%** | Americas: 35% → 44% | North America (27%) |
| Western Europe | 0.3% | **0.1%** | Europe: 23% → 21% | North America (32%) |
| Eastern Europe | 29.1% | **41.9%** | Europe: 29% → 42% | North America (16%) |
| Middle East & Africa | 6.3% | **21.0%** | Middle East & Africa: 6% → 21% | South Asia (25%) |
| South Asia | 31.7% | **56.9%** | Asia: 54% → 74% | East Asia (12%) |
| East Asia | 33.0% | **46.1%** | Asia: 56% → 78% | South Asia (25%) |
| Southeast Asia | 1.5% | **11.3%** | Asia: 48% → 62% | South Asia (31%) |
| Oceania | 5.6% | **9.5%** | Oceania: 6% → 10% | North America (34%) |

By continent: the share of each continent's people whose guessed region is on the right
continent (the dashed line is each continent's starting point, its share of the data):

<img src="results/multi_doodle_by_continent.png" width="640" alt="Right continent by continent, 1 vs. 6 doodles">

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

<img src="results/multi_doodle_confusion.png" width="560" alt="Where the guesses go with 6 doodles">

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

<img src="results/continent_calibration.png" width="440" alt="Calibration: model said vs. actually right">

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
| `src/config.py` | Objects, sample sizes, paths |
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
