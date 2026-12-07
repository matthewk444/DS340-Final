# Results (bonus: pretrained models)

Region prediction, test set (19,197 drawings, chance = 11.1%). ResNet-18 uses ImageNet weights from torchvision, input 64x64 (grayscale repeated to 3 channels, ImageNet normalization).

| Method | Pretrained on | Region accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels (baseline) | none | 12.6% | |
| Deep CNN from scratch (ours) | none | 17.1% | 43.7% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.0% | 42.7% |
| ResNet-18 fine-tuned (all layers) | ImageNet photos | 20.7% | 49.7% |

## Accuracy by true region

| Region | Deep CNN from scratch (ours) | ResNet-18 frozen + logistic regression | ResNet-18 fine-tuned (all layers) |
|---|---|---|---|
| North America | 29.6% | 17.5% | 23.8% |
| Latin America | 2.1% | 12.5% | 11.6% |
| Western Europe | 1.5% | 7.1% | 7.9% |
| Eastern Europe | 30.8% | 21.6% | 27.9% |
| Middle East & Africa | 5.9% | 12.1% | 13.1% |
| South Asia | 31.4% | 24.0% | 37.1% |
| East Asia | 39.7% | 33.9% | 41.2% |
| Southeast Asia | 1.7% | 10.6% | 10.1% |
| Oceania | 11.6% | 13.6% | 13.3% |
