# Results: continent confidence

A continent's probability is the sum of its regions' probabilities. Simulated people (20,000 per row): test drawings of different objects from the same region, by different people; region probabilities multiplied across doodles.

| Continent | Regions | Share of the data (starting point) |
|---|---|---|
| Asia | South Asia, East Asia, Southeast Asia | 33.3% |
| Europe | Western Europe, Eastern Europe | 22.2% |
| Americas | North America, Latin America | 22.2% |
| Middle East & Africa | Middle East & Africa | 11.1% |
| Oceania | Oceania | 11.1% |

## Continent accuracy

Always guessing Asia: 33.3%.

| Doodles | Deep CNN | ResNet-18 fine-tuned |
|---|---|---|
| 1 | 36.2% | 39.3% |
| 2 | 39.7% | 43.7% |
| 3 | 41.5% | 47.4% |
| 4 | 43.5% | 50.4% |
| 5 | 45.1% | 53.3% |
| 6 | 46.7% | 55.3% |
| 7 | 48.2% | 58.9% |
| 8 | 49.6% | 60.7% |
| 9 | 51.0% | 62.3% |
| 10 | 52.4% | 63.8% |

## How sure the model is of each person's true continent (Deep CNN)

Average probability given to the person's true continent, next to the starting point.

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 38% | 55% |
| Europe | 22% | 23% | 26% |
| Americas | 22% | 24% | 33% |
| Middle East & Africa | 11% | 12% | 16% |
| Oceania | 11% | 12% | 13% |

## Calibration (Deep CNN): can the percentages be trusted?

Every "x% sure the person is from continent c" statement, grouped by x. Trustworthy = the actual rate matches what the model said.

**1 doodle**

| Model said | Average said | Actually right | Statements |
|---|---|---|---|
| 0%-10% | 8% | 8% | 10,784 |
| 10%-20% | 13% | 13% | 44,850 |
| 20%-30% | 24% | 25% | 29,457 |
| 30%-40% | 34% | 34% | 9,972 |
| 40%-50% | 44% | 42% | 2,929 |
| 50%-60% | 54% | 58% | 1,241 |
| 60%-70% | 64% | 65% | 558 |
| 70%-80% | 74% | 70% | 175 |

**6 doodles**

| Model said | Average said | Actually right | Statements |
|---|---|---|---|
| 0%-10% | 6% | 6% | 30,359 |
| 10%-20% | 14% | 14% | 35,793 |
| 20%-30% | 24% | 25% | 14,397 |
| 30%-40% | 35% | 34% | 7,853 |
| 40%-50% | 45% | 43% | 4,402 |
| 50%-60% | 55% | 52% | 2,615 |
| 60%-70% | 65% | 62% | 1,725 |
| 70%-80% | 75% | 75% | 1,288 |
| 80%-90% | 85% | 82% | 1,041 |
| 90%-100% | 94% | 94% | 527 |

## Example

- 1 doodle from a person from South Asia: **35% Americas** (starting point 22%); most likely region North America (21%). All continents: Asia 16%, Europe 23%, Americas 35%, Middle East & Africa 11%, Oceania 14%.
- 6 doodles from a person from South Asia: **67% Asia** (starting point 33%); most likely region South Asia (49%). All continents: Asia 67%, Europe 8%, Americas 11%, Middle East & Africa 11%, Oceania 2%.

Charts: `continent_accuracy.png`, `continent_calibration.png`.
