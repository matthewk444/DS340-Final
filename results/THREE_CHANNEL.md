# Results: 1-channel vs. 3-channel deep CNN

Same network and training settings; the 3-channel model also sees the drawing order (early ink dim, late ink bright) and the stroke direction (each stroke dim to bright). Test set: 19,197 drawings. Chance: 11.1% exact, 33.3% top 3.

## One doodle

| Model | Accuracy | Top-3 |
|---|---|---|
| 1 channel (ink) | 17.1% | 43.7% |
| 3 channels (ink + order + direction) | **18.6%** | **46.2%** |

Standard error of one accuracy here is about ±0.3 pt.

| Region | 1 channel | 3 channels |
|---|---|---|
| North America | 29.6% | 25.3% |
| Latin America | 2.1% | 2.6% |
| Western Europe | 1.5% | 1.1% |
| Eastern Europe | 30.8% | 36.8% |
| Middle East & Africa | 5.9% | 27.3% |
| South Asia | 31.4% | 33.9% |
| East Asia | 39.7% | 38.7% |
| Southeast Asia | 1.7% | 0.2% |
| Oceania | 11.6% | 1.4% |

| Object | 1 channel | 3 channels |
|---|---|---|
| house | 17.9% | 21.3% |
| power outlet | 22.5% | 21.1% |
| bread | 16.2% | 17.7% |
| mailbox | 18.4% | 17.5% |
| bus | 14.8% | 18.7% |
| car | 17.3% | 18.7% |
| tree | 18.3% | 21.7% |
| cup | 14.1% | 17.4% |
| chair | 17.7% | 19.7% |
| face | 17.3% | 16.0% |
| snowman | 21.6% | 21.9% |
| sun | 16.4% | 17.8% |
| hat | 15.5% | 15.2% |
| bicycle | 13.0% | 18.2% |
| teapot | 15.7% | 15.9% |

## Several doodles per person

Simulated people (20,000 per row, the same people for both models): test drawings of different objects from the same region, by different people; region probabilities multiplied.

| Doodles | 1 channel (ink): exact | top 3 | 3 channels (ink + order + direction): exact | top 3 |
|---|---|---|---|---|
| 1 | 17.4% | 43.8% | 18.4% | 46.2% |
| 2 | 19.9% | 47.6% | 22.1% | 51.2% |
| 3 | 22.2% | 51.9% | 24.6% | 55.5% |
| 4 | 24.0% | 54.2% | 27.2% | 58.8% |
| 5 | 25.9% | 56.2% | 28.8% | 60.2% |
| 6 | 26.9% | 58.3% | 29.8% | 63.2% |

Chart: `three_channel.png`.

## Right continent (what the game shows)

Starting point: always guessing Asia is right 33.3% of the time.

| Model | 1 doodle | 6 doodles |
|---|---|---|
| 1 channel (ink) | 35.2% | 44.7% |
| 3 channels (ink + order + direction) | 37.1% | 48.9% |

## Unfinished drawings

First 25 / 50 / 75 / 100% of the points, as in `PARTIAL.md`. Both models were trained on complete drawings.

| Model | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 1 channel (ink) | 12.4% | 13.4% | 15.4% | 17.1% |
| 3 channels (ink + order + direction) | 12.9% | 15.1% | 17.1% | 18.6% |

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
