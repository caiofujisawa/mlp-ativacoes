"""Verificação numérica dos gradientes (diferenças finitas) para todas as ativações."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.mlp import MLP
from src import activations as A


def numeric_check(act, eps=1e-5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 5))
    y = rng.integers(0, 3, size=8)
    net = MLP(5, [6, 4], 3, activation=act, seed=1)
    zs, acts = net.forward(X)
    dW, _ = net.backward(zs, acts, y)
    max_rel = 0.0
    for li, W in enumerate(net.W):
        for _ in range(10):
            i, j = rng.integers(W.shape[0]), rng.integers(W.shape[1])
            old = W[i, j]
            W[i, j] = old + eps; lp = net.loss(net.predict_proba(X), y)
            W[i, j] = old - eps; lm = net.loss(net.predict_proba(X), y)
            W[i, j] = old
            num = (lp - lm) / (2 * eps)
            rel = abs(num - dW[li][i, j]) / max(1e-8, abs(num) + abs(dW[li][i, j]))
            max_rel = max(max_rel, rel)
    return max_rel


def test_all():
    for name in A.REGISTRY:
        err = numeric_check(name)
        assert err < 1e-4, (name, err)
        print(f"{name:11s} erro relativo máx = {err:.2e}  OK")


if __name__ == "__main__":
    test_all()
