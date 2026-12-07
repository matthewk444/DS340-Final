# Results (Part 3: partial drawings)

Deep CNN, test set (19,197 drawings, chance = 11.1%). A partial drawing is the first X% of its points, re-scaled to fill the box.

## Region accuracy (top-3 in brackets)

| Trained on | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| complete | 12.4% (35.5%) | 13.4% (37.2%) | 15.4% (40.9%) | 17.1% (43.7%) |
| mixed | 13.3% (37.4%) | 14.3% (38.7%) | 14.9% (39.4%) | 15.1% (40.3%) |

Chart: `accuracy_vs_completeness.png`. Example partial drawings: `partial_samples.png`.
