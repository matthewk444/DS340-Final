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
- [x] **Bonus** — pretrained ResNet-18 (ImageNet) vs. our CNN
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

## Partial drawings (Part 3)

How well does the region CNN guess before a drawing is finished? A partial drawing is
the first 25 / 50 / 75 / 100% of its points in drawing order, re-scaled to fill the box
(the same thing the app does while someone is drawing; `render(strokes, fraction=...)`).
We compare the deep CNN trained on complete drawings with one trained on mixed
drawings (each training drawing at a random 25/50/75/100%).

```bash
.venv/bin/python -m src.partial render                  # partial test set + mixed training images
.venv/bin/python -m src.train --model deep --data mixed # deep CNN on mixed drawings
.venv/bin/python -m src.partial evaluate                # -> results/PARTIAL.md, accuracy_vs_completeness.png
```

We also trained one model per stage, each only on drawings 25%, 50% or 75% complete (same
network and settings), and tested every model at every stage
(`results/FRACTION_MODELS.md`, `results/train_vs_test_fraction.png`):

```bash
.venv/bin/python -m src.train_f25   # also src.train_f50, src.train_f75 (shared code: src/fraction_models.py)
```

## Pretrained model (bonus)

No pretrained model predicts *region* from doodles, so we use transfer learning: ResNet-18
trained on ImageNet photos (torchvision weights), with the 64×64 drawings inverted to black
ink on white, repeated to 3 channels and normalized with ImageNet's mean and std.

```bash
.venv/bin/python -m src.pretrained linear    # frozen ResNet-18 features + logistic regression
.venv/bin/python -m src.pretrained finetune  # fine-tune all layers (Adam, lr 1e-4, early stopping)
```

| Method | Region accuracy | Top-3 |
|---|---|---|
| Deep CNN from scratch (ours) | 17.0% | 44.3% |
| ResNet-18 frozen + logistic regression | 17.5% | 43.8% |
| ResNet-18 fine-tuned | **21.7%** | **50.7%** |

Full tables: [`results/PRETRAINED.md`](results/PRETRAINED.md).

## Several doodles per person

Does asking for more doodles help? We simulate people by combining test drawings of different
objects from the same region (multiplying the models' region probabilities). With the
fine-tuned ResNet-18, accuracy goes from 21.9% with one doodle to 50.8% with ten
(`results/MULTI_DOODLE.md`, `results/multi_doodle.png`).

```bash
.venv/bin/python -m src.multi_doodle
```

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for the full tables and
`results/confusion_matrix.png` for the confusion matrix. Partial drawings:
[`results/PARTIAL.md`](results/PARTIAL.md) and `results/accuracy_vs_completeness.png`.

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
