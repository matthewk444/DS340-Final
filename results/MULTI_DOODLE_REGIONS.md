# Results: several doodles per person, by region (deep CNN)

Simulated people (5,000 per region and row): test drawings of different objects from the same region, by different people; region probabilities multiplied. Chance = 11.1% for the exact region.

| True region | 1 doodle | 6 doodles | Right continent (1 → 6 doodles) | Most common wrong guess (6 doodles) |
|---|---|---|---|---|
| North America | 38.2% | **55.1%** | Americas: 43% → 63% | Middle East & Africa (9%) |
| Latin America | 5.4% | **16.8%** | Americas: 35% → 44% | North America (27%) |
| Western Europe | 0.3% | **0.1%** | Europe: 23% → 21% | North America (32%) |
| Eastern Europe | 29.1% | **41.9%** | Europe: 29% → 42% | North America (16%) |
| Middle East & Africa | 6.3% | **21.0%** | Middle East & Africa: 6% → 21% | South Asia (25%) |
| South Asia | 31.7% | **56.9%** | Asia: 54% → 74% | East Asia (12%) |
| East Asia | 33.0% | **46.1%** | Asia: 56% → 78% | South Asia (25%) |
| Southeast Asia | 1.5% | **11.3%** | Asia: 48% → 62% | South Asia (31%) |
| Oceania | 5.6% | **9.5%** | Oceania: 6% → 10% | North America (34%) |

## By continent

Share of each continent's people guessed on the right continent (any of its regions), next to the starting point (the continent's share of the data).

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 53% | **71%** |
| Europe | 22% | 26% | **31%** |
| Americas | 22% | 39% | **53%** |
| Middle East & Africa | 11% | 6% | **21%** |
| Oceania | 11% | 6% | **10%** |

Charts: `multi_doodle_by_region.png` (accuracy per region), `multi_doodle_by_continent.png` (right continent per continent), `multi_doodle_confusion.png` (where the guesses go with 6 doodles).
