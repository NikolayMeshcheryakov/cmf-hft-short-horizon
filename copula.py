"""Копула-преобразование признаков (идея Клима): значение → его ранг среди значений трейна → квантиль
нормального распределения. Тяжёлые хвосты и выбросы перестают тянуть линейную модель.

Таблица квантилей строится только по трейну (по каждому инструменту), к новым данным применяется та же
таблица — поэтому преобразование причинное: в момент t нужен только сам признак в момент t.
"""
import numpy as np
from scipy.special import ndtri

N_Q = 401                       # узлов таблицы квантилей
SAMPLE = 400_000                # строк трейна для таблицы (случайная выборка по всем дням)


def cop_fit(train, seed=0):
    """train — список (день, X, Y). → Q (N_Q × F): квантили каждого признака на трейне."""
    rng = np.random.default_rng(seed)
    n_all = sum(len(X) for _, X, _ in train)
    take = min(1.0, SAMPLE / max(n_all, 1))
    parts = []
    for _, X, _ in train:
        k = max(1, int(round(len(X) * take)))
        idx = rng.choice(len(X), min(k, len(X)), replace=False)
        parts.append(np.asarray(X[idx], np.float64))
    S = np.vstack(parts)
    S = np.where(np.isfinite(S), S, np.nan)
    Q = np.nanquantile(S, np.linspace(0, 1, N_Q), axis=0)
    Q = np.where(np.isfinite(Q), Q, 0.0)
    # строго возрастающие узлы (у дискретных признаков много одинаковых значений)
    eps = 1e-12 * (1.0 + np.abs(Q))
    Q = np.maximum.accumulate(Q + np.arange(N_Q)[:, None] * eps, axis=0)
    return Q


def cop_apply(X, Q):
    """X (n × F) → нормальные «оценки» той же формы. NaN → 0 (середина распределения)."""
    X = np.asarray(X, np.float64)
    Q = np.asarray(Q, np.float64)
    u_grid = np.linspace(0, 1, Q.shape[0])
    lo, hi = 0.5 / Q.shape[0], 1 - 0.5 / Q.shape[0]
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        x = X[:, j]
        u = np.interp(np.nan_to_num(x, nan=np.nan), Q[:, j], u_grid)
        out[:, j] = np.where(np.isfinite(x), ndtri(np.clip(u, lo, hi)), 0.0)
    return out
