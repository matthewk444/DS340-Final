# Results (Part 3: one model per drawing stage)

Deep CNN, region test accuracy on drawings 25 / 50 / 75 / 100% complete (test set, chance = 11.1%, top-3 in brackets). Every model is the same network with the same training settings; only the training images differ.

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 25% only | **16.0%** (41.4%) | 14.2% (38.5%) | 12.9% (36.5%) | 11.8% (34.7%) |
| 50% only | 13.3% (37.8%) | **15.2%** (40.6%) | 14.3% (39.0%) | 13.2% (37.7%) |
| 75% only | 12.2% (35.2%) | 14.4% (38.7%) | **15.6%** (41.0%) | 14.7% (40.1%) |
| 100% only (complete) | 12.4% (35.5%) | 13.4% (37.2%) | 15.4% (40.9%) | **17.1%** (43.7%) |
| mixed 25/50/75/100% | 13.3% (37.4%) | 14.3% (38.7%) | 14.9% (39.4%) | 15.1% (40.3%) |

Bold = a model tested on the same stage it was trained on. Grid figure: `train_vs_test_fraction.png`.
