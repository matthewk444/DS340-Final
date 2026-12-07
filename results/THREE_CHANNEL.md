# Results: 1-channel vs. 3-channel deep CNN

Same network and training settings; the 3-channel model also sees the drawing order (early ink dim, late ink bright) and the stroke direction (each stroke dim to bright). Test set: 12,276 drawings. Chance: 11.1% exact, 33.3% top 3.

## One doodle

| Model | Accuracy | Top-3 |
|---|---|---|
| 1 channel (ink) | 17.0% | 44.3% |
| 3 channels (ink + order + direction) | **19.8%** | **47.8%** |

Standard error of one accuracy here is about ±0.3 pt.

| Region | 1 channel | 3 channels |
|---|---|---|
| North America | 37.9% | 35.4% |
| Latin America | 5.7% | 12.2% |
| Western Europe | 0.3% | 4.5% |
| Eastern Europe | 28.7% | 26.0% |
| Middle East & Africa | 6.1% | 25.0% |
| South Asia | 32.3% | 21.1% |
| East Asia | 34.2% | 48.1% |
| Southeast Asia | 1.5% | 2.5% |
| Oceania | 5.8% | 3.1% |

| Object | 1 channel | 3 channels |
|---|---|---|
| house | 16.4% | 22.7% |
| power outlet | 20.9% | 24.3% |
| bread | 15.6% | 18.7% |
| mailbox | 14.4% | 17.4% |
| bus | 15.0% | 18.7% |
| car | 16.6% | 19.1% |
| tree | 19.5% | 21.6% |
| cup | 17.5% | 17.8% |
| chair | 17.7% | 20.2% |
| face | 15.6% | 17.9% |

## Several doodles per person

Simulated people (20,000 per row, the same people for both models): test drawings of different objects from the same region, by different people; region probabilities multiplied.

| Doodles | 1 channel (ink): exact | top 3 | 3 channels (ink + order + direction): exact | top 3 |
|---|---|---|---|---|
| 1 | 16.6% | 44.0% | 19.9% | 47.6% |
| 2 | 20.2% | 49.1% | 23.3% | 53.8% |
| 3 | 22.6% | 53.2% | 26.7% | 58.4% |
| 4 | 25.1% | 55.9% | 29.1% | 61.6% |
| 5 | 27.5% | 58.3% | 30.9% | 64.5% |
| 6 | 28.6% | 60.5% | 32.6% | 66.9% |

Chart: `three_channel.png`.

## Right continent (what the game shows)

Starting point: always guessing Asia is right 33.3% of the time.

| Model | 1 doodle | 6 doodles |
|---|---|---|
| 1 channel (ink) | 36.2% | 46.7% |
| 3 channels (ink + order + direction) | 38.6% | 51.9% |

## Unfinished drawings

First 25 / 50 / 75 / 100% of the points, as in `PARTIAL.md`. Both models were trained on complete drawings.

| Model | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 1 channel (ink) | 12.1% | 13.7% | 15.0% | 17.0% |
| 3 channels (ink + order + direction) | 13.1% | 15.9% | 18.3% | 19.8% |

## Which way people draw circles (no model)

First stroke of face and cup drawings, when it is a large closed loop; share drawn clockwise (on screen). All drawings in data/, all splits.

| Region | Face: clockwise | Face: n | Cup: clockwise | Cup: n |
|---|---|---|---|---|
| North America | 12% | 1,464 | 23% | 933 |
| Latin America | 14% | 1,393 | 20% | 904 |
| Western Europe | 11% | 1,474 | 22% | 869 |
| Eastern Europe | 13% | 1,446 | 18% | 855 |
| Middle East & Africa | 27% | 1,536 | 36% | 910 |
| South Asia | 14% | 1,072 | 33% | 535 |
| East Asia | 35% | 1,388 | 32% | 940 |
| Southeast Asia | 17% | 1,263 | 26% | 901 |
| Oceania | 14% | 1,459 | 19% | 866 |

Samples of the three channels: `three_channel_samples.png`.
