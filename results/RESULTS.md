# Results (Part 2: CNNs on complete drawings)

Test set: 19,197 drawings not seen in training, balanced over 9 regions (chance = 11.1%).

| Method | Region accuracy | Top-3 |
|---|---|---|
| Always guess most common region | 11.1% | |
| Logistic regression (28x28 pixels) | 12.6% | |
| small CNN | 15.1% | 40.6% |
| deep CNN | 17.1% | 43.7% |

## CNN accuracy by true region

| Region | small CNN | deep CNN |
|---|---|---|
| North America | 16.4% | 29.6% |
| Latin America | 3.9% | 2.1% |
| Western Europe | 10.0% | 1.5% |
| Eastern Europe | 26.4% | 30.8% |
| Middle East & Africa | 5.2% | 5.9% |
| South Asia | 32.1% | 31.4% |
| East Asia | 31.2% | 39.7% |
| Southeast Asia | 5.6% | 1.7% |
| Oceania | 5.5% | 11.6% |

## CNN accuracy by object

| Object | small CNN | deep CNN |
|---|---|---|
| power outlet | 16.6% | 22.5% |
| snowman | 19.1% | 21.6% |
| mailbox | 15.1% | 18.4% |
| tree | 14.8% | 18.3% |
| house | 15.9% | 17.9% |
| chair | 18.3% | 17.7% |
| car | 13.7% | 17.3% |
| face | 12.5% | 17.3% |
| sun | 13.9% | 16.4% |
| bread | 15.8% | 16.2% |
| teapot | 14.2% | 15.7% |
| hat | 14.0% | 15.5% |
| bus | 13.2% | 14.8% |
| cup | 15.5% | 14.1% |
| bicycle | 13.4% | 13.0% |


## Object recognition (small CNN, what is drawn)

Test accuracy: **92.6%** over 15 objects (chance = 7%).

Confusion matrix (deep CNN): `confusion_matrix.png`. Example drawings: `samples.png`.
