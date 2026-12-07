# Results: several doodles per person, by region (deep CNN)

Simulated people (5,000 per region and row): test drawings of different objects from the same region, by different people; region probabilities multiplied. Chance = 11.1% for the exact region.

| True region | 1 doodle | 6 doodles | Right continent (1 → 6 doodles) | Most common wrong guess (6 doodles) |
|---|---|---|---|---|
| North America | 30.6% | **41.7%** | Americas: 32% → 45% | Oceania (14%) |
| Latin America | 1.9% | **5.9%** | Americas: 23% → 29% | North America (23%) |
| Western Europe | 1.6% | **8.6%** | Europe: 27% → 24% | North America (21%) |
| Eastern Europe | 31.6% | **28.1%** | Europe: 33% → 38% | East Asia (13%) |
| Middle East & Africa | 6.0% | **21.6%** | Middle East & Africa: 6% → 22% | North America (19%) |
| South Asia | 31.0% | **41.8%** | Asia: 54% → 68% | East Asia (18%) |
| East Asia | 40.6% | **62.9%** | Asia: 60% → 81% | South Asia (11%) |
| Southeast Asia | 1.6% | **13.8%** | Asia: 47% → 59% | East Asia (30%) |
| Oceania | 11.4% | **19.1%** | Oceania: 11% → 19% | North America (25%) |

## By continent

Share of each continent's people guessed on the right continent (any of its regions), next to the starting point (the continent's share of the data).

| True continent | Starting point | 1 doodle | 6 doodles |
|---|---|---|---|
| Asia | 33% | 54% | **69%** |
| Europe | 22% | 30% | **31%** |
| Americas | 22% | 27% | **37%** |
| Middle East & Africa | 11% | 6% | **22%** |
| Oceania | 11% | 11% | **19%** |

Charts: `multi_doodle_by_region.png` (accuracy per region), `multi_doodle_by_continent.png` (right continent per continent), `multi_doodle_confusion.png` (where the guesses go with 6 doodles).
