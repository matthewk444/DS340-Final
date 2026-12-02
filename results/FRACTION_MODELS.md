# Results (Part 3: one model per drawing stage)

Deep CNN, region test accuracy on drawings 25 / 50 / 75 / 100% complete (test set, chance = 11.1%, top-3 in brackets). Every model is the same network with the same training settings; only the training images differ.

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **15.4%** (41.1%) | 14.0% (38.7%) | 12.9% (37.3%) | 12.9% (36.8%) |
| 50% only | 13.8% (38.3%) | **16.3%** (42.6%) | 16.2% (42.0%) | 15.0% (40.3%) |
| 75% only | 12.5% (35.8%) | 15.3% (40.9%) | **17.0%** (44.2%) | 16.7% (43.3%) |
| 100% only (complete) | 12.1% (35.9%) | 13.7% (38.4%) | 15.0% (41.6%) | **17.0%** (44.3%) |
| mixed 25/50/75/100% | 14.1% (38.8%) | 15.8% (40.8%) | 16.1% (42.1%) | 15.7% (41.5%) |

Bold = a model tested on the same stage it was trained on. Grid figure: `train_vs_test_fraction.png`.
