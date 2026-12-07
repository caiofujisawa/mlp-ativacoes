"""Experimentos: influência da função de ativação e da arquitetura em MLPs.

E1 - Comparação de 8 ativações em arquitetura fixa [128, 64] (10 sementes)
E2 - Grade profundidade x largura para 4 ativações (3 sementes)
E3 - Fluxo de gradiente por camada na inicialização (rede com 10 camadas ocultas)
E4 - Rede profunda [64]x8 com as 8 ativações (5 sementes)
"""
import json
import os
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import activations as A
from .data import load
from .mlp import MLP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

EPOCHS = 100
LR = 1e-3
BATCH = 64
ALL_ACTS = list(A.REGISTRY)

DATA = load(seed=42)


def epochs_to(curve, thr):
    for i, v in enumerate(curve):
        if v >= thr:
            return i + 1
    return np.nan


def run(cfg):
    exp, act, hidden, seed = cfg
    Xtr, Xva, Xte, ytr, yva, yte = DATA
    net = MLP(Xtr.shape[1], hidden, 10, activation=act, seed=seed)
    h = net.fit(Xtr, ytr, Xva, yva, epochs=EPOCHS, batch_size=BATCH, lr=LR)
    pred = net.predict(Xte)
    dead = net.dead_fraction(Xtr)
    return {
        "exp": exp, "activation": act, "depth": len(hidden), "width": hidden[0],
        "arch": "-".join(map(str, hidden)), "seed": seed, "n_params": net.n_params,
        "test_acc": float((pred == yte).mean()),
        "test_f1_macro": float(f1_score(yte, pred, average="macro")),
        "best_val_acc": max(h["val_acc"]), "best_epoch": net.best_epoch,
        "epochs_to_95": epochs_to(h["val_acc"], 0.95),
        "final_train_loss": h["train_loss"][-1],
        "train_time_s": net.train_time,
        "dead_frac_mean": float(np.mean(dead)),
        "history": h,
    }


def run_many(cfgs, name, procs=2):
    with Pool(procs) as p:
        rows = p.map(run, cfgs, chunksize=1)
    hist = {f"{r['activation']}|{r['arch']}|{r['seed']}": r.pop("history") for r in rows}
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"{name}.csv"), index=False)
    with open(os.path.join(RES, f"{name}_history.json"), "w") as f:
        json.dump(hist, f)
    return df


def e1():
    cfgs = [("E1", a, [128, 64], s) for a, s in product(ALL_ACTS, range(10))]
    return run_many(cfgs, "e1_activations")


def e2():
    acts = ["sigmoid", "tanh", "relu", "gelu"]
    cfgs = [("E2", a, [w] * d, s)
            for a, d, w, s in product(acts, [1, 2, 4, 8], [16, 64, 256], range(3))]
    return run_many(cfgs, "e2_architecture")


def e3(depth=10, width=64, seeds=5):
    """Norma do gradiente de cada matriz de pesos na inicialização."""
    Xtr, _, _, ytr, _, _ = DATA
    rows = []
    for act, s in product(ALL_ACTS, range(seeds)):
        net = MLP(Xtr.shape[1], [width] * depth, 10, activation=act, seed=s)
        for layer, g in enumerate(net.layer_grad_norms(Xtr, ytr), start=1):
            rows.append({"activation": act, "seed": s, "layer": layer, "grad_norm": g})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "e3_gradient_flow.csv"), index=False)
    return df


def e4():
    cfgs = [("E4", a, [64] * 8, s) for a, s in product(ALL_ACTS, range(5))]
    return run_many(cfgs, "e4_deep")


if __name__ == "__main__":
    import sys
    os.makedirs(RES, exist_ok=True)
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4"]
    for w in which:
        print("Executando", w, flush=True)
        globals()[w]()
    print("Concluído.")
