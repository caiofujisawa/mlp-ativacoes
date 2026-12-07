"""Funções de ativação e suas derivadas, implementadas em NumPy.

Cada ativação expõe:
    forward(z)  -> a = f(z)
    backward(z) -> f'(z)  (derivada em relação à pré-ativação z)
"""
import numpy as np
from math import sqrt, pi

SQRT_2_OVER_PI = sqrt(2.0 / pi)

# Constantes da SELU (Klambauer et al., 2017)
SELU_ALPHA = 1.6732632423543772
SELU_LAMBDA = 1.0507009873554805


def _sigmoid(z):
    # forma numericamente estável
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class Activation:
    name = "base"
    init = "he"  # esquema de inicialização recomendado

    def forward(self, z):
        raise NotImplementedError

    def backward(self, z):
        raise NotImplementedError


class Sigmoid(Activation):
    name, init = "sigmoid", "xavier"

    def forward(self, z):
        return _sigmoid(z)

    def backward(self, z):
        s = _sigmoid(z)
        return s * (1.0 - s)


class Tanh(Activation):
    name, init = "tanh", "xavier"

    def forward(self, z):
        return np.tanh(z)

    def backward(self, z):
        return 1.0 - np.tanh(z) ** 2


class ReLU(Activation):
    name, init = "relu", "he"

    def forward(self, z):
        return np.maximum(0.0, z)

    def backward(self, z):
        return (z > 0).astype(z.dtype)


class LeakyReLU(Activation):
    name, init = "leaky_relu", "he"

    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, z):
        return np.where(z > 0, z, self.alpha * z)

    def backward(self, z):
        return np.where(z > 0, 1.0, self.alpha)


class ELU(Activation):
    name, init = "elu", "he"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def forward(self, z):
        return np.where(z > 0, z, self.alpha * np.expm1(np.minimum(z, 0)))

    def backward(self, z):
        return np.where(z > 0, 1.0, self.alpha * np.exp(np.minimum(z, 0)))


class SELU(Activation):
    name, init = "selu", "lecun"

    def forward(self, z):
        return SELU_LAMBDA * np.where(z > 0, z, SELU_ALPHA * np.expm1(np.minimum(z, 0)))

    def backward(self, z):
        return SELU_LAMBDA * np.where(z > 0, 1.0, SELU_ALPHA * np.exp(np.minimum(z, 0)))


class GELU(Activation):
    """Aproximação por tanh (Hendrycks & Gimpel, 2016)."""
    name, init = "gelu", "he"

    def forward(self, z):
        u = SQRT_2_OVER_PI * (z + 0.044715 * z ** 3)
        return 0.5 * z * (1.0 + np.tanh(u))

    def backward(self, z):
        u = SQRT_2_OVER_PI * (z + 0.044715 * z ** 3)
        t = np.tanh(u)
        du = SQRT_2_OVER_PI * (1.0 + 3 * 0.044715 * z ** 2)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t ** 2) * du


class Swish(Activation):
    """Swish / SiLU com beta = 1 (Ramachandran et al., 2017)."""
    name, init = "swish", "he"

    def forward(self, z):
        return z * _sigmoid(z)

    def backward(self, z):
        s = _sigmoid(z)
        return s + z * s * (1.0 - s)


REGISTRY = {
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "relu": ReLU,
    "leaky_relu": LeakyReLU,
    "elu": ELU,
    "selu": SELU,
    "gelu": GELU,
    "swish": Swish,
}

LABELS = {
    "sigmoid": "Sigmoide",
    "tanh": "Tanh",
    "relu": "ReLU",
    "leaky_relu": "Leaky ReLU",
    "elu": "ELU",
    "selu": "SELU",
    "gelu": "GELU",
    "swish": "Swish",
}


def get(name):
    return REGISTRY[name]()
