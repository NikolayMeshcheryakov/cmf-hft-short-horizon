"""Онлайн-подстройка ансамбля внутри дня (фильтр Калмана поверх прогнозов участников). Только читает
готовые прогнозы — ничего не обучает. Нужен numba: py -3.13 -m pip install numba

Идея (как Kalman у Константина, но поверх наших 6 моделей): прогноз = θ_t · z_t, где z_t — прогнозы
участников, делённые на их масштаб (как в ensemble.py), а θ_t — веса, которые плавно подстраиваются
внутри дня. Утром каждого дня θ = статические веса ансамбля × общий масштаб. Шум состояния q — насколько
быстро веса могут уходить (q = 0 и p0 = 0 — обычный ансамбль, это проверка).

ПРИЧИННОСТЬ. Таргет точки s (горизонт H) известен только в момент s + 10 мс + H. Поэтому в момент t
фильтр обновляется только по точкам s ≤ t − lag, lag = ceil((H + 10 мс) / 500 мс): 2 шага для 500 мс,
5 для 2 с, 17 для 8 с. На прореженных днях внутренней проверки (каждая 5-я точка) — в строках с запасом.

Честность выбора: q и p0 выбираются на внутренней проверке (май–июль, прогнозы моделей до 30.04);
на валидации считается только выбранный вариант (остальные — справочно).

Два варианта: «веса» (подстраиваются веса каждого участника) и «масштаб» (только общий множитель
ансамбля — меньше степеней свободы, устойчивее, когда прогнозы участников сильно похожи).

  py -3.13 online_ens.py                       (веса ens15_c, участники из них)
  py -3.13 online_ens.py --weights results\\ens16_weights.json
"""
import argparse
import json
import math
import os
import re
import time

import numpy as np

from common import HORIZONS, TARGET_INSTRUMENTS
from metric import day_corr

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:                                   # без numba работает, но очень медленно (только для тестов)
    HAVE_NUMBA = False

    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]

FULL = 172_800
H_MS = {"y_500ms": 500, "y_2s": 2000, "y_8s": 8000}
DELAY_MS = 10
SHORT = {"BTCUSDT_PERP": "BTC", "ETHUSDT_PERP": "ETH", "SOLUSDT_PERP": "SOL", "1000PEPEUSDT_PERP": "1000PEPE"}


@njit(cache=True)
def kf_run(Z, y, lag, theta0, q, p0, r, out):
    """Фильтр Калмана, состояние — веса (случайное блуждание с шумом q на строку). В строке t прогноз
    θ·z_t; перед ним — обновление по строке t − lag (её таргет к моменту t уже известен)."""
    n, k = Z.shape
    th = theta0.copy()
    P = np.zeros((k, k))
    for i in range(k):
        P[i, i] = p0
    Pz = np.zeros(k)
    for t in range(n):
        s = t - lag
        if s >= 0:
            ys = y[s]
            if ys == ys:                               # таргет есть (не NaN)
                S = r
                for i in range(k):
                    acc = 0.0
                    for j in range(k):
                        acc += P[i, j] * Z[s, j]
                    Pz[i] = acc
                    S += Z[s, i] * acc
                e = ys
                for i in range(k):
                    e -= th[i] * Z[s, i]
                for i in range(k):
                    th[i] += Pz[i] / S * e
                for i in range(k):
                    for j in range(k):
                        P[i, j] -= Pz[i] * Pz[j] / S
        for i in range(k):
            P[i, i] += q
        p = 0.0
        for i in range(k):
            p += th[i] * Z[t, i]
        out[t] = p


def lag_rows(h, gap):
    steps = math.ceil((H_MS[h] + DELAY_MS) / 500)    # шагов 500-мс сетки до того, как таргет известен
    return math.ceil(steps / gap)


def days_of(pdir, inst):
    return sorted(fn[:-4] for fn in os.listdir(os.path.join(pdir, "_y", inst)))


def load(pdir, members, std, inst, d):
    """→ (Z (n, 3, k) прогнозы участников / их масштаб, пропуски = 0; Y (n, 3))."""
    Y = np.load(os.path.join(pdir, "_y", inst, f"{d}.npy")).astype(np.float64)
    Z = np.zeros((len(Y), len(HORIZONS), len(members)))
    for k, m in enumerate(members):
        P = np.load(os.path.join(pdir, m, inst, f"{d}.npy")).astype(np.float64)
        for j, h in enumerate(HORIZONS):
            s = std[m].get(inst, {}).get(h)
            if s:
                Z[:, j, k] = np.nan_to_num(P[:, j], nan=0.0, posinf=0.0, neginf=0.0) / s
    return Z, Y


def score(cells):
    return float(np.mean([np.mean(v) for v in cells.values()]))


def run_period(pdir, members, std, W, scale, configs, log_every=50):
    """→ {конфиг: {(инструмент, горизонт): [корреляции по дням]}}, {конфиг: {(день, инстр., гор.): корр.}}."""
    cells = {c: {} for c in configs}
    daily = {c: {} for c in configs}
    t0, n_done = time.time(), 0
    for inst in TARGET_INSTRUMENTS:
        for d in days_of(pdir, inst):
            Z, Y = load(pdir, members, std, inst, d)
            n = len(Y)
            gap = 1 if n == FULL else FULL // n
            for j, h in enumerate(HORIZONS):
                sig, g = scale[(inst, h)]
                y = Y[:, j] / sig
                ok = np.isfinite(y)
                if ok.sum() < 100:
                    continue
                w = np.asarray(W[inst][h], np.float64)
                Zj = np.ascontiguousarray(Z[:, j, :])
                Zs = np.ascontiguousarray((Zj @ w)[:, None])     # статический ансамбль одним столбцом
                out = np.empty(n)
                for c in configs:
                    mode, q, p0 = c
                    if mode == "веса":
                        kf_run(Zj, y, lag_rows(h, gap), g * w, q * gap, p0, 1.0, out)
                    else:                                       # «масштаб»: один множитель ансамбля
                        kf_run(Zs, y, lag_rows(h, gap), np.array([g]), q * gap, p0, 1.0, out)
                    r = float(day_corr(out[ok], y[ok]))
                    cells[c].setdefault((inst, h), []).append(r)
                    daily[c][(d, inst, h)] = r
            n_done += 1
            if n_done % log_every == 0:
                print(f"     {n_done} инструмент-дней, {time.time() - t0:.0f} с")
    return cells, daily


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.path.join("results", "ens15_c_weights.json"))
    ap.add_argument("--internal-dir", default=r"D:\hft\preds\internal")
    ap.add_argument("--valid-dir", default=r"D:\hft\preds\valid")
    ap.add_argument("--results", default="results")
    ap.add_argument("--q", type=float, nargs="+", default=[1e-9, 1e-8, 1e-7, 1e-6, 1e-5])
    ap.add_argument("--p0", type=float, nargs="+", default=[1e-4, 1e-3])
    ap.add_argument("--modes", nargs="+", default=["веса", "масштаб"], choices=["веса", "масштаб"],
                    help="веса — подстраиваются веса всех участников; масштаб — только общий множитель")
    ap.add_argument("--allow-slow", action="store_true", help="без numba (только для тестов на малых данных)")
    a = ap.parse_args()
    if not HAVE_NUMBA and not a.allow_slow:
        raise SystemExit("нужен numba:  py -3.13 -m pip install numba")
    with open(a.weights, encoding="utf-8") as f:
        W = json.load(f)
    mem_int = W["members"]
    mem_val = [re.sub(r"^int(1\d)_", r"val\1_", m) for m in mem_int]
    std = {}
    for m in mem_int + mem_val:
        with open(os.path.join(a.results, f"{m}_predstd.json"), encoding="utf-8") as f:
            std[m] = json.load(f)
    print(f"веса {a.weights}: участники {', '.join(mem_int)}; на валидации {', '.join(mem_val)}")
    print(f"numba: {'да' if HAVE_NUMBA else 'НЕТ (медленно)'}")

    # 1) масштабы по внутренней проверке: std таргета клетки и наклон таргета на статический ансамбль
    acc = {}
    for inst in TARGET_INSTRUMENTS:
        for d in days_of(a.internal_dir, inst):
            Z, Y = load(a.internal_dir, mem_int, std, inst, d)
            for j, h in enumerate(HORIZONS):
                e = Z[:, j, :] @ np.asarray(W["weights"][inst][h], np.float64)
                y = Y[:, j]
                ok = np.isfinite(y)
                s = acc.setdefault((inst, h), np.zeros(4))
                s += [float((y[ok] ** 2).sum()), float(ok.sum()), float((e[ok] * y[ok]).sum()), float((e[ok] ** 2).sum())]
    scale = {}
    for c, (yy, n, ey, ee) in acc.items():
        sig = math.sqrt(yy / max(n, 1)) or 1.0
        scale[c] = (sig, (ey / sig) / ee if ee > 0 else 0.0)

    configs = [("веса", 0.0, 0.0)] + [(m, q, p0) for m in a.modes for q in a.q for p0 in a.p0]
    lab = lambda c: "статический ансамбль" if c[1:] == (0.0, 0.0) else f"{c[0]}: q {c[1]:.0e}, p0 {c[2]:.0e}"

    # 2) внутренняя проверка: все варианты, выбор лучшего
    print("\n=== 2. внутренняя проверка (май–июль): выбор q и p0")
    t0 = time.time()
    ci, _ = run_period(a.internal_dir, mem_int, std, W["weights"], scale, configs)
    base_i = score(ci[configs[0]])
    for c in configs:
        print(f"  {lab(c):24} SCORE {score(ci[c]):.4f}  ({score(ci[c]) - base_i:+.4f})")
    best = max(configs[1:], key=lambda c: score(ci[c]))
    print(f"  выбран: {lab(best)}  ({time.time() - t0:.0f} с)")

    # 3) валидация: статический и выбранный (остальные — справочно)
    print("\n=== 3. валидация (июль–сентябрь)")
    t0 = time.time()
    cv, dv = run_period(a.valid_dir, mem_val, std, W["weights"], scale, configs)
    base_v = score(cv[configs[0]])
    for c in configs:
        mark = "  <- выбран на внутренней" if c == best else ""
        print(f"  {lab(c):24} SCORE {score(cv[c]):.4f}  ({score(cv[c]) - base_v:+.4f}){mark}")
    days = sorted({d for d, _, _ in dv[best]})
    gain = [np.mean([dv[best][k] - dv[configs[0]][k] for k in dv[best] if k[0] == d]) for d in days]
    print(f"  выбранный лучше статического в {sum(g > 0 for g in gain)} днях из {len(days)}  ({time.time() - t0:.0f} с)")
    print(f"\n  по клеткам (статический → выбранный):")
    print(f"  {'':10} {'500 ms':>17} {'2 s':>17} {'8 s':>17}")
    for inst in TARGET_INSTRUMENTS:
        print(f"  {SHORT[inst]:10} " + " ".join(
            f"{np.mean(cv[configs[0]][(inst, h)]):.4f} → {np.mean(cv[best][(inst, h)]):.4f}" for h in HORIZONS))


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
