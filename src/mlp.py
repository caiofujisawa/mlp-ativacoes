"""Perceptron Multicamadas (MLP) implementado do zero em NumPy.

- Camadas totalmente conectadas com ativação configurável
- Saída softmax + entropia cruzada
- Retropropagação (Rumelhart et al., 1986)
- Otimizador Adam (Kingma & Ba, 2015)
- Inicialização Xavier/Glorot, He ou LeCun conforme a ativação
"""
import time
import numpy as np

from . import activations as A


def init_weights(fan_in, fan_out, scheme, rng):
    if scheme == "xavier":  # Glorot & Bengio (2010), versão normal
        std = np.sqrt(2.0 / (fan_in + fan_out))
    elif scheme == "he":  # He et al. (2015)
        std = np.sqrt(2.0 / fan_in)
    elif scheme == "lecun":  # usada com SELU (Klambauer et al., 2017)
        std = np.sqrt(1.0 / fan_in)
    else:
        raise ValueError(scheme)
    return rng.normal(0.0, std, size=(fan_in, fan_out))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, n_in, hidden, n_out, activation="relu", init=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.act = A.get(activation)
        self.activation = activation
        self.hidden = list(hidden)
        scheme = init or self.act.init
        sizes = [n_in] + self.hidden + [n_out]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            # camada de saída (softmax) usa Xavier
            s = scheme if i < len(sizes) - 2 else "xavier"
            self.W.append(init_weights(sizes[i], sizes[i + 1], s, self.rng))
            self.b.append(np.zeros(sizes[i + 1]))

    @property
    def n_params(self):
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    # ---------------- propagação ----------------
    def forward(self, X):
        zs, acts = [], [X]
        a = X
        L = len(self.W)
        for i in range(L):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            a = softmax(z) if i == L - 1 else self.act.forward(z)
            acts.append(a)
        return zs, acts

    def predict_proba(self, X):
        return self.forward(X)[1][-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    @staticmethod
    def loss(P, y):
        n = y.shape[0]
        return float(-np.log(P[np.arange(n), y] + 1e-12).mean())

    def backward(self, zs, acts, y):
        n = y.shape[0]
        L = len(self.W)
        dW, db = [None] * L, [None] * L
        delta = acts[-1].copy()
        delta[np.arange(n), y] -= 1.0
        delta /= n  # gradiente de softmax + entropia cruzada
        for i in range(L - 1, -1, -1):
            dW[i] = acts[i].T @ delta
            db[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * self.act.backward(zs[i - 1])
        return dW, db

    # ---------------- diagnóstico ----------------
    def layer_grad_norms(self, X, y):
        zs, acts = self.forward(X)
        dW, _ = self.backward(zs, acts, y)
        return [float(np.linalg.norm(g)) for g in dW]

    def dead_fraction(self, X):
        """Fração de neurônios ocultos com saída ~0 para TODAS as amostras."""
        zs, acts = self.forward(X)
        fr = []
        for a in acts[1:-1]:
            dead = np.all(np.abs(a) < 1e-8, axis=0)
            fr.append(float(dead.mean()))
        return fr

    # ---------------- treino ----------------
    def fit(self, Xtr, ytr, Xval, yval, epochs=100, batch_size=64, lr=1e-3,
            beta1=0.9, beta2=0.999, eps=1e-8, verbose=False):
        mW = [np.zeros_like(w) for w in self.W]
        vW = [np.zeros_like(w) for w in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        vb = [np.zeros_like(b) for b in self.b]
        t = 0
        hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        best = (-1.0, None, 0)
        n = Xtr.shape[0]
        t0 = time.perf_counter()
        for ep in range(epochs):
            idx = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                bi = idx[start:start + batch_size]
                zs, acts = self.forward(Xtr[bi])
                dW, db = self.backward(zs, acts, ytr[bi])
                t += 1
                for i in range(len(self.W)):
                    for p, g, m, v in ((self.W, dW, mW, vW), (self.b, db, mb, vb)):
                        m[i] = beta1 * m[i] + (1 - beta1) * g[i]
                        v[i] = beta2 * v[i] + (1 - beta2) * g[i] ** 2
                        mh = m[i] / (1 - beta1 ** t)
                        vh = v[i] / (1 - beta2 ** t)
                        p[i] -= lr * mh / (np.sqrt(vh) + eps)
            Ptr, Pval = self.predict_proba(Xtr), self.predict_proba(Xval)
            tl, vl = self.loss(Ptr, ytr), self.loss(Pval, yval)
            ta = float((Ptr.argmax(1) == ytr).mean())
            va = float((Pval.argmax(1) == yval).mean())
            for k, val in zip(hist, (tl, vl, ta, va)):
                hist[k].append(val)
            if va > best[0]:
                best = (va, ([w.copy() for w in self.W], [b.copy() for b in self.b]), ep)
            if verbose:
                print(f"ep {ep+1:3d} loss {tl:.4f} val_acc {va:.4f}")
        self.train_time = time.perf_counter() - t0
        # restaura os pesos com melhor acurácia de validação
        self.W, self.b = best[1]
        self.best_epoch = best[2] + 1
        self.history = hist
        return hist
