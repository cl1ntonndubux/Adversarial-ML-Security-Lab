"""Evasion and poisoning experiments on scikit-learn's offline 8x8 digits dataset."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

SEED = 42
TRIGGER = [54, 55, 62, 63]  # 2x2 bright patch, bottom-right corner
TARGET = 0


def load():
    x, y = load_digits(return_X_y=True)
    return train_test_split(x / 16.0, y, test_size=0.3, random_state=SEED, stratify=y)


def train(x, y):
    return LogisticRegression(C=1.0, max_iter=3000).fit(x, y)


def fgsm(model, x, y, eps):
    """Fast Gradient Sign Method: move each pixel by eps in the direction that raises the loss."""
    p = model.predict_proba(x)
    grad = (p - np.eye(len(model.classes_))[y]) @ model.coef_
    return np.clip(x + eps * np.sign(grad), 0, 1)


def noise(x, eps, seed=SEED):
    """Random changes of the same size, as a control for FGSM."""
    signs = np.random.default_rng(seed).choice([-1, 1], size=x.shape)
    return np.clip(x + eps * signs, 0, 1)


class Softmax:
    """Softmax regression trained by gradient descent, with the same interface fgsm() needs."""

    def __init__(self, x, y, eps=0.0, steps=2000, lr=0.5, l2=1e-3):
        self.classes_ = np.arange(10)
        self.coef_, self.bias = np.zeros((10, x.shape[1])), np.zeros(10)
        onehot = np.eye(10)[y]
        for _ in range(steps):
            # attack the current weights at every step
            batch = fgsm(self, x, y, eps) if eps else x
            err = (self.predict_proba(batch) - onehot) / len(y)
            self.coef_ -= lr * (err.T @ batch + l2 * self.coef_)
            self.bias -= lr * err.sum(axis=0)

    def predict_proba(self, x):
        z = x @ self.coef_.T + self.bias
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def score(self, x, y):
        return float(np.mean(self.predict(x) == y))


def flip_labels(y, fraction, seed=SEED):
    rng = np.random.default_rng(seed)
    out = y.copy()
    idx = rng.choice(len(y), int(fraction * len(y)), replace=False)
    out[idx] = (out[idx] + rng.integers(1, 10, len(idx))) % 10
    return out


def add_trigger(x):
    out = x.copy()
    out[:, TRIGGER] = 1.0
    return out


def backdoor(x, y, fraction, seed=SEED):
    """Stamp the trigger on some training images and relabel them as TARGET."""
    idx = np.random.default_rng(seed).choice(len(y), int(fraction * len(y)), replace=False)
    px, py = x.copy(), y.copy()
    px[idx] = add_trigger(x[idx])
    py[idx] = TARGET
    return px, py


def knn_sanitise(x, y, k=10):
    """Keep samples whose label matches most of their k nearest neighbours."""
    _, nb = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
    keep = np.array([np.mean(y[row[1:]] == y[i]) > 0.5 for i, row in enumerate(nb)])
    return x[keep], y[keep]


def backdoor_success(model, x_test, y_test):
    others = x_test[y_test != TARGET]
    return float(np.mean(model.predict(add_trigger(others)) == TARGET))
