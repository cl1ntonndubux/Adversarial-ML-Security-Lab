# Results

Train 1257, test 540, seed 42.

## 1. Evasion (accuracy)

| eps | random noise | FGSM | FGSM, plain softmax | FGSM, adversarially trained |
|---|---|---|---|---|
| 0 | 96.7% | 96.7% | 96.9% | 93.5% |
| 0.05 | 96.7% | 85.7% | 86.1% | 87.8% |
| 0.1 | 95.7% | 64.3% | 66.7% | 76.5% |
| 0.15 | 93.9% | 37.2% | 39.8% | 57.6% |
| 0.2 | 92.2% | 10.6% | 14.1% | 35.9% |

## 2. Label-flipping poisoning (clean test accuracy)

| flipped | no defence | kNN sanitising |
|---|---|---|
| 0% | 96.7% | 95.2% |
| 10% | 94.4% | 94.8% |
| 20% | 93.1% | 93.9% |
| 30% | 90.4% | 92.6% |
| 40% | 88.0% | 91.9% |

## 3. Backdoor poisoning

| poisoned | defence | clean accuracy | backdoor success |
|---|---|---|---|
| 0% | none | 96.7% | 0.0% |
| 0% | kNN | 95.2% | 0.0% |
| 2% | none | 96.1% | 77.8% |
| 2% | kNN | 95.4% | 7.0% |
| 5% | none | 96.7% | 96.5% |
| 5% | kNN | 95.4% | 62.3% |
| 10% | none | 96.3% | 98.6% |
| 10% | kNN | 94.6% | 94.7% |
