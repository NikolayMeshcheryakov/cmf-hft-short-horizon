"""Кусочно-линейное разложение признаков (ESL гл. 5.2 — линейный сплайн с узлами по квантилям трейна).

Признак x → K чисел clip((x − e_k) / (e_{k+1} − e_k), 0, 1), k = 0…K−1, где e — квантили x на трейне.
Линейная модель на таких столбцах — аддитивная модель (ESL гл. 9.1, GAM): своя кусочно-линейная функция
у каждого признака, без взаимодействий. Узлы считаются только по трейну (по каждому инструменту) и
дальше не меняются — преобразование причинное: в момент t нужен только сам признак в момент t.
Сырые признаки остаются (идут первыми), разложение добавляется справа.
"""
import numpy as np

SAMPLE = 400_000
CHUNK = 20_000          # строк за раз: 20 000 × 117 признаков × 17 столбцов × 8 байт ≈ 0.3 ГБ, а не 10+ ГБ на день


def ple_fit(train, bins, seed=0):
    """train — список (день, X, Y). → E (F × (bins+1)): узлы по квантилям трейна."""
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
    E = np.nanquantile(S, np.linspace(0, 1, bins + 1), axis=0).T
    return np.where(np.isfinite(E), E, 0.0)


def ple_apply(X, E):
    """X (n × F) без NaN → (n × F·(1+bins)): сырые признаки и их разложение."""
    X = np.asarray(X, np.float64)
    E = np.asarray(E, np.float64)
    lo = E[:, :-1]
    wd = np.maximum(E[:, 1:] - lo, 1e-9)
    Z = np.clip((X[:, :, None] - lo[None]) / wd[None], 0.0, 1.0)
    return np.hstack([X, Z.reshape(len(X), -1)])


def ple_predict(X, E, a, b):
    """a + ple_apply(X, E) @ b по кускам строк: полный разложенный массив в памяти не держим."""
    X = np.asarray(X, np.float64)
    b = np.asarray(b, np.float64)
    out = np.empty(len(X))
    for s in range(0, len(X), CHUNK):
        out[s:s + CHUNK] = a + ple_apply(X[s:s + CHUNK], E) @ b
    return out
