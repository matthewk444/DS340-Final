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
| 1 | 35.2% | 38.2% |
| 2 | 38.0% | 42.4% |
| 3 | 40.6% | 45.7% |
| 4 | 42.4% | 48.4% |
| 5 | 43.8% | 51.6% |
| 6 | 44.7% | 53.6% |
| 7 | 45.8% | 55.3% |
| 8 | 47.5% | 56.8% |
| 9 | 48.3% | 58.8% |
| 10 | 49.5% | 60.0% |
| 11 | 50.6% | 61.6% |
| 12 | 51.0% | 62.5% |
| 13 | 52.7% | 63.9% |
| 14 | 52.8% | 64.9% |
| 15 | 53.9% | 66.0% |

## How sure the model is of each person's true continent (Deep CNN)

Average probability given to the person's true continent, next to the starting point.

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 38% | 54% |
| Europe | 22% | 23% | 27% |
| Americas | 22% | 23% | 28% |
| Middle East & Africa | 11% | 12% | 15% |
| Oceania | 11% | 12% | 15% |

## Calibration (Deep CNN): can the percentages be trusted?

Every "x% sure the person is from continent c" statement, grouped by x. Trustworthy = the actual rate matches what the model said.

**1 doodle**

| Model said | Average said | Actually right | Statements |
|---|---|---|---|
| 0%-10% | 8% | 8% | 12,017 |
| 10%-20% | 14% | 14% | 42,644 |
| 20%-30% | 24% | 24% | 30,789 |
| 30%-40% | 34% | 33% | 9,915 |
| 40%-50% | 44% | 45% | 2,531 |
| 50%-60% | 54% | 53% | 1,201 |
| 60%-70% | 64% | 56% | 577 |
| 70%-80% | 74% | 67% | 237 |

**6 doodles**

| Model said | Average said | Actually right | Statements |
|---|---|---|---|
| 0%-10% | 6% | 6% | 28,709 |
| 10%-20% | 15% | 15% | 35,397 |
| 20%-30% | 24% | 25% | 17,995 |
| 30%-40% | 34% | 34% | 7,751 |
| 40%-50% | 44% | 44% | 3,707 |
| 50%-60% | 55% | 51% | 2,110 |
| 60%-70% | 65% | 59% | 1,510 |
| 70%-80% | 75% | 70% | 1,158 |
| 80%-90% | 85% | 80% | 956 |
| 90%-100% | 94% | 92% | 707 |

## Example

- 1 doodle from a person from South Asia: **42% Asia** (starting point 33%); most likely region East Asia (18%). All continents: Asia 42%, Europe 19%, Americas 18%, Middle East & Africa 10%, Oceania 10%.
- 6 doodles from a person from South Asia: **50% Asia** (starting point 33%); most likely region Southeast Asia (19%). All continents: Asia 50%, Europe 13%, Americas 11%, Middle East & Africa 16%, Oceania 9%.

Charts: `continent_accuracy.png`, `continent_calibration.png`.
