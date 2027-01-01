# Adversarial ML Security Lab

Attacks on a small image classifier, and defences measured against them.
Runs offline on a laptop CPU using scikit-learn's 8x8 digits dataset.

## Experiments
1. **Evasion:** FGSM against random noise of the same size, then adversarial training.
2. **Label-flipping poisoning:** defended by removing samples that disagree with their neighbours.
3. **Backdoor poisoning:** a 2x2 trigger makes the model answer "0"; same defence.

## Run
    pip install -r requirements.txt
    python -m pytest -q
    python run_experiments.py

## What the results show (full tables in reports/results.md)
- At eps 0.1, FGSM cut accuracy from 96.7% to 64.3%; random noise only to 95.7%.
- Adversarial training raised accuracy under attack at eps 0.15 from 39.8% to 57.6%,
  and lowered clean accuracy from 96.9% to 93.5%.
- kNN sanitising helped against label flipping (40% flipped: 88.0% to 91.9%).
- Poisoning 2% of training data gave a 77.8% backdoor success rate while clean accuracy
  stayed at 96.1%. kNN sanitising reduced it to 7.0%, but failed at 10% (94.7%).

## A mistake worth recording
My first defence generated adversarial examples once, from a separate model, and it made
robustness worse. Regenerating them against the current weights at every step fixed it.

## Limitations
- Linear models and a tiny dataset; results do not transfer directly to deep networks.
- White-box attack (the attacker knows the weights), single-step FGSM only.
- One random seed.
- For education: all attacks target a model trained locally.
