# Results (Part 3: partial drawings)

Deep CNN, test set (12,276 drawings, chance = 11.1%). A partial drawing is the first X% of its points, re-scaled to fill the box.

## Region accuracy (top-3 in brackets)

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| complete | 12.1% (35.9%) | 13.7% (38.4%) | 15.0% (41.6%) | 17.0% (44.3%) |
| mixed | 14.1% (38.8%) | 15.8% (40.8%) | 16.1% (42.1%) | 15.7% (41.5%) |

Chart: `accuracy_vs_completeness.png`. Example partial drawings: `partial_samples.png`.
