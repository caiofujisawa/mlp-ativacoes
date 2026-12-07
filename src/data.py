"""Carregamento e pré-processamento do dataset Optical Recognition of Handwritten Digits."""
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load(seed=42):
    """Divisão estratificada 60/20/20 (treino/validação/teste) e padronização z-score.

    O scaler é ajustado apenas no treino para evitar vazamento de dados.
    """
    X, y = load_digits(return_X_y=True)
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te), y_tr, y_va, y_te
