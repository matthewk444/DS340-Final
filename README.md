# Doodle Region CNN

DS 340 final project (Fall 2026) — Lauren Kang, Matthew Kim.

Can a CNN guess which region of the world someone is from by looking at how they doodle?
We use the [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset),
which tags every drawing with the artist's country.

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

Open http://localhost:8340. Draw one of the 10 objects; after every stroke (and while
drawing) the page shows what the drawing looks like (object CNN, like Quick, Draw!),
the predicted region (deep CNN), how confident each model is, and the probability for
all 9 regions.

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
| `app/server.py` | FastAPI: page, `/predict`, `/metrics` |
| `app/index.html` | Canvas and live prediction (plain HTML/CSS/JS) |

## Code sources

- Data format and URLs: Quick, Draw! dataset documentation.
- Reference project: [google_sketcher](https://github.com/elleryqueenhomels/google_sketcher).
- Pretrained ResNet-18 ImageNet weights from torchvision (`resnet18(weights="DEFAULT")`).
- Claude (Anthropic) helped write the pipeline and training code; we reviewed and
  will document our own changes here as the project continues.
