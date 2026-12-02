# Results (bonus: pretrained models)

Region prediction, test set (12,276 drawings, chance = 11.1%). ResNet-18 uses ImageNet weights from torchvision, input 64x64 (grayscale repeated to 3 channels, ImageNet normalization).

| Method | Pretrained on | Region accuracy | Top-3 |
|---|---|---|---|
| Logistic regression on pixels (baseline) | none | 13.7% | |
| Deep CNN from scratch (ours) | none | 17.0% | 44.3% |
| ResNet-18 frozen + logistic regression | ImageNet photos | 17.5% | 43.8% |
| ResNet-18 fine-tuned (all layers) | ImageNet photos | 21.7% | 50.7% |

## Accuracy by true region

| Region | Deep CNN from scratch (ours) | ResNet-18 frozen + logistic regression | ResNet-18 fine-tuned (all layers) |
|---|---|---|---|
| North America | 37.9% | 18.5% | 32.0% |
| Latin America | 5.7% | 13.6% | 13.3% |
| Western Europe | 0.3% | 8.4% | 7.8% |
| Eastern Europe | 28.7% | 20.9% | 23.8% |
| Middle East & Africa | 6.1% | 13.5% | 17.7% |
| South Asia | 32.3% | 21.6% | 37.6% |
| East Asia | 34.2% | 33.7% | 40.4% |
| Southeast Asia | 1.5% | 12.0% | 10.4% |
| Oceania | 5.8% | 15.5% | 12.2% |
