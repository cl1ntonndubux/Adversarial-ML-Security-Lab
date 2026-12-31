import numpy as np

from advlab.core import *

xtr, xte, ytr, yte = load()
model = train(xtr, ytr)


def test_baseline():
    assert model.score(xte, yte) > 0.9


def test_fgsm_stays_within_budget():
    adv = fgsm(model, xte, yte, 0.1)
    assert np.abs(adv - xte).max() <= 0.1 + 1e-9
    assert adv.min() >= 0 and adv.max() <= 1


def test_fgsm_beats_random_noise():
    assert model.score(fgsm(model, xte, yte, 0.1), yte) < model.score(noise(xte, 0.1), yte)


def test_flip_changes_exact_fraction():
    assert np.sum(flip_labels(ytr, 0.2) != ytr) == int(0.2 * len(ytr))


def test_backdoor_does_not_modify_input():
    before = xtr.copy()
    backdoor(xtr, ytr, 0.1)
    assert np.array_equal(before, xtr)


def test_adversarial_training_improves_robustness():
    plain, hard = Softmax(xtr, ytr), Softmax(xtr, ytr, eps=0.1)
    assert hard.score(fgsm(hard, xte, yte, 0.15), yte) > plain.score(fgsm(plain, xte, yte, 0.15), yte)
