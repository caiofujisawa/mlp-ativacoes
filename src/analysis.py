"""Gera tabelas, testes estatísticos e figuras a partir dos CSVs em results/."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import activations as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

ORDER = list(A.REGISTRY)
LAB = A.LABELS
# paleta categórica validada para daltonismo, em ordem fixa (uma cor por ativação)
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600",
                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ------------------------------------------------------------------ figuras
def fig_activations():
    z = np.linspace(-4, 4, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k in ORDER:
        a = A.get(k)
        ls = "--" if k == "leaky_relu" else "-"
        ax[0].plot(z, a.forward(z), lw=2, ls=ls, color=COLORS[k], label=LAB[k])
        ax[1].plot(z, a.backward(z), lw=2, ls=ls, color=COLORS[k], label=LAB[k])
    ax[0].set(title="Funções de ativação f(z)", xlabel="z", ylim=(-2, 4))
    ax[1].set(title="Derivadas f'(z)", xlabel="z", ylim=(-0.2, 1.3))
    ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig1_ativacoes.png")


def fig_e1(e1):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    order = e1.groupby("activation").test_acc.mean().reindex(ORDER).sort_values().index
    for i, k in enumerate(order):
        v = e1[e1.activation == k].test_acc * 100
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color=INK, lw=1.5), boxprops=dict(color=INK2),
                   whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(v))
        ax.scatter(i + jitter, v, s=22, color=COLORS[k], edgecolor="white", lw=0.8, zorder=3)
    ax.set_xticks(range(len(order)), [LAB[k] for k in order])
    ax.set(ylabel="Acurácia no teste (%)",
           title="E1 — Acurácia por ativação, MLP [128, 64], 10 sementes")
    save(fig, "fig2_e1_acuracia.png")


def fig_e1_curves(name="e1_activations_history.json", out="fig3_e1_curvas.png",
                  title="E1 — Perda de validação média por época (MLP [128, 64])"):
    with open(os.path.join(RES, name)) as f:
        H = json.load(f)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k in ORDER:
        curves = np.array([h["val_loss"] for key, h in H.items() if key.split("|")[0] == k])
        ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(0), lw=2,
                color=COLORS[k], label=LAB[k])
    ax.set(yscale="log", xlabel="Época", ylabel="Perda (entropia cruzada, log)", title=title)
    ax.legend(ncol=4, loc="upper right", fontsize=8)
    save(fig, out)


def fig_e2(e2):
    acts = ["sigmoid", "tanh", "relu", "gelu"]
    depths, widths = [1, 2, 4, 8], [16, 64, 256]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    g = e2.groupby(["activation", "depth", "width"]).test_acc.mean() * 100
    vmin, vmax = g.min(), g.max()
    for ax, k in zip(axes, acts):
        M = np.array([[g[(k, d, w)] for w in widths] for d in depths])
        im = ax.imshow(M, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for i in range(len(depths)):
            for j in range(len(widths)):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] > (vmin + vmax) / 2 + 10 else INK)
        ax.set_xticks(range(3), widths)
        ax.set_yticks(range(4), depths)
        ax.set_xlabel("Largura (neurônios/camada)")
        ax.set_title(LAB[k])
        ax.grid(False)
    axes[0].set_ylabel("Profundidade (camadas ocultas)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("Acurácia média no teste (%)")
    fig.suptitle("E2 — Profundidade × largura (média de 3 sementes)", y=1.02)
    save(fig, "fig4_e2_arquitetura.png")


def fig_e3(e3):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    m = e3.groupby(["activation", "layer"]).grad_norm.mean()
    for k in ORDER:
        s = m[k]
        ls = "--" if k == "leaky_relu" else "-"  # Leaky ReLU quase sobrepõe a ReLU
        ax.plot(s.index, s.values, marker="o", ms=5, lw=2, ls=ls, color=COLORS[k], label=LAB[k],
                mfc="white" if k == "leaky_relu" else COLORS[k])
    ax.set(yscale="log", xlabel="Camada (1 = mais próxima da entrada)",
           ylabel="‖∂L/∂W‖ (log)",
           title="E3 — Norma do gradiente por camada na inicialização (10 × 64)")
    ax.set_xticks(sorted(e3.layer.unique()))
    ax.legend(ncol=2, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig5_e3_gradiente.png")


def fig_e4(e1, e4):
    a = e1.groupby("activation").test_acc.agg(["mean", "std"]).reindex(ORDER) * 100
    b = e4.groupby("activation").test_acc.agg(["mean", "std"]).reindex(ORDER) * 100
    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - 0.2, a["mean"], 0.38, yerr=a["std"], color="#84b9f3", label="Rasa [128, 64]",
           edgecolor="white", lw=2, error_kw=dict(ecolor=INK2, lw=1))
    ax.bar(x + 0.2, b["mean"], 0.38, yerr=b["std"], color="#1757ac", label="Profunda [64]×8",
           edgecolor="white", lw=2, error_kw=dict(ecolor=INK2, lw=1))
    ax.set_xticks(x, [LAB[k] for k in ORDER])
    lo = max(0, min(a["mean"].min(), b["mean"].min()) - 10)
    ax.set(ylim=(lo, 100), ylabel="Acurácia no teste (%)",
           title="E1 vs. E4 — Efeito de aprofundar a rede em cada ativação")
    ax.legend(loc="lower right")
    save(fig, "fig6_e4_profunda.png")


# ------------------------------------------------------------------ tabelas
def summary(df):
    g = df.groupby("activation")
    t = pd.DataFrame({
        "acc_mean": g.test_acc.mean() * 100, "acc_std": g.test_acc.std() * 100,
        "f1_mean": g.test_f1_macro.mean() * 100,
        "epochs_to_95": g.epochs_to_95.mean(), "best_epoch": g.best_epoch.mean(),
        "train_loss": g.final_train_loss.mean(), "time_s": g.train_time_s.mean(),
        "dead_frac": g.dead_frac_mean.mean() * 100,
        "n_reach_95": g.epochs_to_95.apply(lambda s: int(s.notna().sum())),
        "n": g.size(),
    }).reindex(ORDER)
    return t


def stats_tests(e1):
    piv = e1.pivot(index="seed", columns="activation", values="test_acc")[ORDER]
    fr = stats.friedmanchisquare(*[piv[c] for c in ORDER])
    rows = []
    for c in ORDER:
        if c == "relu":
            continue
        diff = piv[c] - piv["relu"]
        p = stats.wilcoxon(piv[c], piv["relu"]).pvalue if (diff != 0).any() else 1.0
        rows.append({"activation": c, "mean_diff_vs_relu_pp": diff.mean() * 100, "p_raw": p})
    w = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    m = len(w)  # correção de Holm
    adj, running = [], 0.0
    for i, p in enumerate(w.p_raw):
        running = max(running, min(1.0, (m - i) * p))
        adj.append(running)
    w["p_holm"] = adj
    ranks = piv.rank(axis=1, ascending=False).mean().reindex(ORDER)
    return fr, w, ranks


def main():
    os.makedirs(FIG, exist_ok=True)
    e1 = pd.read_csv(os.path.join(RES, "e1_activations.csv"))
    e2 = pd.read_csv(os.path.join(RES, "e2_architecture.csv"))
    e3 = pd.read_csv(os.path.join(RES, "e3_gradient_flow.csv"))
    e4 = pd.read_csv(os.path.join(RES, "e4_deep.csv"))

    fig_activations(); fig_e1(e1); fig_e1_curves(); fig_e2(e2); fig_e3(e3); fig_e4(e1, e4)
    fig_e1_curves("e4_deep_history.json", "fig7_e4_curvas.png",
                  "E4 — Perda de validação média por época (MLP [64]×8)")

    s1, s4 = summary(e1), summary(e4)
    s1.to_csv(os.path.join(RES, "summary_e1.csv"))
    s4.to_csv(os.path.join(RES, "summary_e4.csv"))
    fr, w, ranks = stats_tests(e1)
    w.to_csv(os.path.join(RES, "stats_e1_wilcoxon_vs_relu.csv"), index=False)

    e2s = (e2.groupby(["activation", "depth", "width"])
             .agg(acc_mean=("test_acc", "mean"), acc_std=("test_acc", "std"),
                  n_params=("n_params", "first"), dead=("dead_frac_mean", "mean"),
                  time_s=("train_time_s", "mean"), best_epoch=("best_epoch", "mean"))
             .reset_index())
    e2s["acc_mean"] *= 100; e2s["acc_std"] *= 100; e2s["dead"] *= 100
    e2s.to_csv(os.path.join(RES, "summary_e2.csv"), index=False)

    e3s = e3.groupby(["activation", "layer"]).grad_norm.mean().unstack()
    e3s["ratio_first_last"] = e3s[1] / e3s[e3s.columns.max()]
    e3s.reindex(ORDER).to_csv(os.path.join(RES, "summary_e3.csv"))

    with open(os.path.join(RES, "stats_e1_friedman.json"), "w") as f:
        json.dump({"statistic": fr.statistic, "pvalue": fr.pvalue,
                   "mean_rank": ranks.to_dict()}, f, indent=2)

    pd.set_option("display.width", 200)
    print("E1\n", s1.round(3)); print("\nE4\n", s4.round(3))
    print("\nFriedman:", fr); print(w.round(4)); print("ranks", ranks.round(2).to_dict())
    print("\nE2\n", e2s.round(2).to_string())
    print("\nE3\n", e3s.reindex(ORDER).round(4).to_string())


if __name__ == "__main__":
    main()
