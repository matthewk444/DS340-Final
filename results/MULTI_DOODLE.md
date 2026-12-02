# Results: several doodles per person

Region accuracy when a person's doodles are combined (probabilities multiplied). 20,000 simulated people per row; each person's doodles are test drawings of different objects from the same region, by different people. Chance = 11.1%. Top-3 in brackets.

| Doodles | Deep CNN | Deep CNN, mixed training | ResNet-18 fine-tuned |
|---|---|---|---|
| 1 | 16.6% (44.0%) | 15.3% (40.9%) | 21.9% (50.9%) |
| 2 | 20.2% (49.1%) | 17.8% (45.3%) | 27.0% (57.8%) |
| 3 | 22.6% (53.2%) | 19.8% (48.2%) | 31.3% (63.1%) |
| 4 | 25.1% (55.9%) | 21.8% (51.7%) | 35.2% (67.3%) |
| 5 | 27.5% (58.3%) | 22.9% (53.3%) | 38.3% (69.8%) |
| 6 | 28.6% (60.5%) | 24.3% (55.5%) | 40.7% (73.0%) |
| 7 | 30.0% (62.8%) | 26.4% (57.5%) | 43.6% (75.2%) |
| 8 | 32.3% (65.0%) | 27.0% (59.0%) | 46.0% (77.1%) |
| 9 | 33.5% (66.3%) | 28.0% (60.6%) | 48.5% (79.0%) |
| 10 | 34.7% (67.5%) | 29.6% (62.1%) | 50.8% (81.2%) |

Chart: `multi_doodle.png`.
