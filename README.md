<h1 align="center">Doodle Region CNN</h1>

<p align="center">
  <b>Can a CNN tell where you're from by how you doodle?</b><br>
  DS 340 final project · Fall 2026 · Lauren Kang & Matthew Kim
</p>

<p align="center">
  <img src="results/samples.png" width="360" alt="Eight drawings per region, as the CNN sees them">
  &nbsp;&nbsp;
  <img src="results/continent_accuracy.png" width="430" alt="Continent accuracy vs. number of doodles">
</p>

We trained CNNs on [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)
drawings, which are tagged with the artist's country, to guess one of **9 world regions**.
One doodle carries only a weak signal, so the game combines a round of **6 doodles** and adds
the regions up into **5 continents**: "62% sure you're from Asia (starting point 33%)".

---

## Results at a glance

Region accuracy on 19,197 test drawings. **Chance is 11.1%**; differences under about 1 point can be noise.

| | Experiment | Result |
|---|---|---|
| 1 | Baselines vs. CNNs | Deep CNN **17.1%** vs. logistic regression 12.6% |
| 2 | Small vs. deep CNN | Deep wins (17.1% vs. 15.1%) with 8× fewer parameters |
| 3 | Object recognition | **92.6%** at telling *what* was drawn: *who* drew it is the hard part |
| 4 | Partial drawings | Accuracy rises as the drawing fills in (12.4% at 25% → 17.1% at 100%) |
| 5 | Pretrained ResNet-18 | Best single-doodle model: **20.7%** (top-3 49.7%) |
| 6 | Several doodles per person | 15 doodles combined: **55.1%** (ResNet-18) |
| 7 | Continents | Right continent 54% with 6 doodles, **66%** with 15; confidence is roughly honest |
| 8 | 3-channel input | Adding stroke order and direction: 17.1% → **18.6%** |

The full walkthrough with every table and chart is in **[`experiments.md`](experiments.md)**;
raw numbers are in [`results/`](results/).

## The game

```bash
.venv/bin/python -m uvicorn app.server:app --port 8340   # then open http://localhost:8340
```

Draw 6 doodles of anything. While you draw, the app shows what your drawing looks like
and a live continent guess that combines everything drawn so far. A world map shades the top
continent's regions by probability and drops a pin on the most likely one; a dropdown shows how
each continent's percentage adds up from its regions.

## How it works

1. **Data:** 15 objects (house, power outlet, bread, mailbox, bus, car, tree, cup, chair, face,
   snowman, sun, hat, bicycle, teapot), recognized drawings only. Countries are grouped into
   9 regions (`src/regions.py`) and balanced to 21,330 drawings each (191,970 total), split
   80 / 10 / 10 by object and region.
2. **Image:** every drawing becomes a 64×64 grayscale image (`src/render.py`, used for training
   *and* the app). A 3-channel version adds drawing order and stroke direction.
3. **Models** (`src/model.py`, class style: Adam, cross-entropy, early stopping):
   - **Small CNN:** 2 conv layers, 3.7M parameters
   - **Deep CNN:** 4 conv + pool blocks, 0.45M parameters (used by the app)
   - **ResNet-18:** pretrained on ImageNet photos, fine-tuned on our drawings
4. **Combining:** region probabilities are multiplied across doodles, then summed per continent.

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.download                 # stream Quick, Draw!, keep a balanced sample
.venv/bin/python -m src.prepare                  # render 64×64 images, split
.venv/bin/python -m src.train --model deep       # also: --model small, --target object
.venv/bin/python -m src.evaluate                 # -> results/RESULTS.md
```

Every other experiment has its own command; see
[How to re-run everything](experiments.md#how-to-re-run-everything).

## Project layout

```
src/        data, rendering, models, training and every experiment
app/        the game: FastAPI server, page, world map
results/    trained models, charts and result tables
```

## Code sources

- [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) documentation;
  reference project [google_sketcher](https://github.com/elleryqueenhomels/google_sketcher).
- ResNet-18 ImageNet weights from torchvision.
- Map shapes: [Natural Earth](https://www.naturalearthdata.com/) 1:110m countries (public domain).
- Claude (Anthropic) helped write the pipeline, training code and UI; we restructured the model
  and training code into the class style.
