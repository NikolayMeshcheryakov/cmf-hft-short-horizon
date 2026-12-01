"""Kalman «как у Константина», версия со второй лекции: своя память фильтра на каждый горизонт и меньший вес
наблюдений в бурные моменты. Только читает готовые прогнозы и кэш, ничего не обучает.

  прогноз_t = θ_t · z_t,  z_t = [ансамбль_t, признак_1, …, признак_k] (признаки делятся на постоянный масштаб)
  θ — рекурсивные наименьшие квадраты с забыванием λ = 1 − 1/N, N — память в шагах 500 мс:
      база по Константину: 500 мс ≈ 1 ч (7 200 шагов), 2 с ≈ 2 ч (14 400), 8 с ≈ 2 дня (345 600);
      пробуем ×0.25, ×1, ×4.
  вес наблюдения w_t = min(1, (vol_ref / vol_t)²), не меньше 0.05 (опция): в бурю фильтр учится осторожнее.
  Состояние фильтра НЕ сбрасывается утром (память 2 дня иначе не имеет смысла): дни идут подряд.
  Старт (начало валидации): θ = [g, 0, …, 0] — ровно статический ансамбль.

ПРИЧИННОСТЬ. Таргет точки s известен в момент s + 10 мс + H, поэтому в момент t фильтр учится только на
точке t − lag, lag = ceil((H + 10 мс) / 500 мс) = 2 / 5 / 17 шагов. На стыке дней хвост прошлого дня
не доучивается (его таргеты приходят уже после полуночи) — это только осторожнее.

ЧЕСТНОСТЬ ВЫБОРА — как kalman2: масштабы (std таргета, наклон g, масштабы признаков, vol_ref) — по отложенной
части трейна (май–июль); вариант выбирается на 1-й половине валидации (15.07–14.08), итог — на 2-й
(15.08–14.09), которую выбор не видел.

  py -3.13 kalman3.py --weights results\\ens20a_weights.json
"""
import argparse
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cache import load_day
from common import HORIZONS, TARGET_INSTRUMENTS
from metric import day_corr
from online_ens import FULL, lag_rows, njit, HAVE_NUMBA

SHORT = {"BTCUSDT_PERP": "BTC", "ETHUSDT_PERP": "ETH", "SOLUSDT_PERP": "SOL", "1000PEPEUSDT_PERP": "PEPE"}
SETS = {
    "4 признака": ["imb1_x_vol", "ofi_5", "micro_bps", "depth_imb_12"],
    "8 признаков": ["imb1_x_vol", "imb1", "ofi_5", "micro_bps", "depth_imb_12", "tflow_5", "q_depl_1", "lead1_ret_2"],
}
ALL_FEATS = SETS["8 признаков"]
MEM = {"y_500ms": 7_200, "y_2s": 14_400, "y_8s": 345_600}
MULTS = (0.25, 1.0, 4.0)
SPLIT = "2026-08-15"
CLIP = 10.0


@njit(cache=True)
def rls_day(Z, y, w, lag, lam, th, P, out):
    """Один день: θ и P меняются на месте (переходят на следующий день). y — NaN, где таргета нет."""
    n, k = Z.shape
    Pz = np.zeros(k)
    for t in range(n):
        s = t - lag
        if s >= 0:
            ys = y[s]
            if ys == ys:
                S = lam / w[s]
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
                        P[i, j] = (P[i, j] - Pz[i] * Pz[j] / S) / lam
        p = 0.0
        for i in range(k):
            p += th[i] * Z[t, i]
        out[t] = p


def val_name(m):
    return re.sub(r"^int(\d+)_", r"val\1_", m)


def ens_pred(pdir, members, std, W, inst, d):
    Y = np.load(os.path.join(pdir, "_y", inst, f"{d}.npy")).astype(np.float64)
    E = np.zeros((len(Y), len(HORIZONS)))
    for k, m in enumerate(members):
        P = np.load(os.path.join(pdir, m, inst, f"{d}.npy")).astype(np.float64)
        for j, h in enumerate(HORIZONS):
            s, w = std[m].get(inst, {}).get(h), W[inst][h][k]
            if s and w:
                E[:, j] += w * np.nan_to_num(P[:, j], nan=0.0, posinf=0.0, neginf=0.0) / s
    return E, Y


def configs():
    c = [("статический", None, 0.0, False)]
    for name in SETS:
        for mult in MULTS:
            for vw in (False, True):
                c.append((name, tuple(SETS[name]), mult, vw))
    return c


def label(c):
    name, _, mult, vw = c
    if name == "статический":
        return name
    return f"{name}, память ×{mult:g}" + (", вес по волат." if vw else "")


def job(args):
    """Один инструмент, все дни валидации подряд: {конфиг: {(день, гор.): корр.}}."""
    inst, pdir, cache_dir, block, members, std, W, scale, fscale, vref = args
    cfgs = configs()
    res = {i: {} for i in range(len(cfgs))}
    days = sorted(fn[:-4] for fn in os.listdir(os.path.join(pdir, "_y", inst)))
    state = {}                                       # (конфиг, гор.) → (θ, P)
    for d in days:
        E, Y = ens_pred(pdir, members, std, W, inst, d)
        r = load_day(cache_dir, block, inst, d, ALL_FEATS + ["vol_bps"])
        if r is None:
            raise SystemExit(f"{inst} {d}: нет дня в кэше {block}")
        F = r[0].astype(np.float64)
        if len(F) != len(Y):
            raise SystemExit(f"{inst} {d}: строк в кэше {len(F)}, в прогнозах {len(Y)}")
        vol = np.nan_to_num(F[:, -1], nan=vref[inst])
        F = np.clip(np.nan_to_num(F[:, :-1]) / fscale[inst], -CLIP, CLIP)
        wv = np.clip((vref[inst] / np.maximum(vol, 1e-9)) ** 2, 0.05, 1.0)
        ones = np.ones(len(Y))
        gap = 1 if len(Y) == FULL else FULL // len(Y)
        out = np.empty(len(Y))
        for j, h in enumerate(HORIZONS):
            sig, g = scale[(inst, h)]
            y = Y[:, j] / sig
            ok = np.isfinite(y)
            if ok.sum() < 100:
                continue
            for i, (name, feats, mult, vw) in enumerate(cfgs):
                if feats is None:
                    res[i][(d, h)] = float(day_corr(E[ok, j], y[ok]))
                    continue
                idx = [ALL_FEATS.index(f) for f in feats]
                Z = np.ascontiguousarray(np.column_stack([E[:, j] * g] + [F[:, x] for x in idx]))
                k = Z.shape[1]
                if (i, h) not in state:
                    th = np.zeros(k); th[0] = 1.0
                    P = np.diag(np.r_[1e-3, np.full(k - 1, 1e-2)])
                    state[(i, h)] = (th, P)
                th, P = state[(i, h)]
                lam = 1.0 - 1.0 / (MEM[h] * mult / gap)
                rls_day(Z, y, wv if vw else ones, lag_rows(h, gap), lam, th, P, out)
                res[i][(d, h)] = float(day_corr(out[ok], y[ok]))
    return inst, res


def score(rows, keep):
    cell = {}
    for (inst, d, h), v in rows.items():
        if keep(d):
            cell.setdefault((inst, h), []).append(v)
    return float(np.mean([np.mean(v) for v in cell.values()])) if len(cell) == 12 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.path.join("results", "ens20a_weights.json"))
    ap.add_argument("--internal-dir", default=r"D:\hft\preds\internal")
    ap.add_argument("--valid-dir", default=r"D:\hft\preds\valid")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--block", default="base+v2+v3+v4")
    ap.add_argument("--results", default="results")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=r"D:\hft\research\kalman3_report.txt")
    a = ap.parse_args()
    if not HAVE_NUMBA:
        raise SystemExit("нужен numba:  py -3.13 -m pip install numba")
    t0 = time.time()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    with open(a.weights, encoding="utf-8") as f:
        Wj = json.load(f)
    W, mem_int = Wj["weights"], Wj["members"]
    mem_val = [val_name(m) for m in mem_int]
    std = {}
    for m in mem_int + mem_val:
        with open(os.path.join(a.results, f"{m}_predstd.json"), encoding="utf-8") as f:
            std[m] = json.load(f)
    say(f"kalman3: веса {a.weights}; участники на валидации {', '.join(mem_val)}")
    say(f"память (шагов 500 мс) база: {MEM}, множители {MULTS}; выбор на 15.07–14.08, итог на 15.08–14.09")

    acc, fsum, vmed = {}, {}, {}
    for inst in TARGET_INSTRUMENTS:
        days = sorted(fn[:-4] for fn in os.listdir(os.path.join(a.internal_dir, "_y", inst)))
        for n_d, d in enumerate(days):
            E, Y = ens_pred(a.internal_dir, mem_int, std, W, inst, d)
            for j, h in enumerate(HORIZONS):
                y, e = Y[:, j], E[:, j]
                ok = np.isfinite(y)
                s = acc.setdefault((inst, h), np.zeros(4))
                s += [float((y[ok] ** 2).sum()), float(ok.sum()), float((e[ok] * y[ok]).sum()), float((e[ok] ** 2).sum())]
            if n_d % 3 == 0:
                r = load_day(a.cache_dir, a.block, inst, d, ALL_FEATS + ["vol_bps"])
                if r is not None:
                    F = np.nan_to_num(r[0].astype(np.float64))
                    fs = fsum.setdefault(inst, np.zeros((2, len(ALL_FEATS))))
                    fs += [(F[:, :-1] ** 2).sum(0), np.full(len(ALL_FEATS), len(F))]
                    vmed.setdefault(inst, []).append(float(np.median(F[:, -1][F[:, -1] > 0])) if (F[:, -1] > 0).any() else 1.0)
    scale = {}
    for c, (yy, n, ey, ee) in acc.items():
        sig = math.sqrt(yy / max(n, 1)) or 1.0
        scale[c] = (sig, (ey / sig) / ee if ee > 0 else 0.0)
    fscale = {inst: np.where(v[0] > 0, np.sqrt(v[0] / np.maximum(v[1], 1)), 1.0) for inst, v in fsum.items()}
    vref = {inst: float(np.median(v)) for inst, v in vmed.items()}
    say(f"масштабы посчитаны ({time.time() - t0:.0f} с); vol_ref: " +
        ", ".join(f"{SHORT[i]} {v:.2f}" for i, v in vref.items()))

    cfgs = configs()
    rows = {i: {} for i in range(len(cfgs))}
    jobs = [(inst, a.valid_dir, a.cache_dir, a.block, mem_val, std, W, scale, fscale, vref) for inst in TARGET_INSTRUMENTS]
    ex = ProcessPoolExecutor(max_workers=min(a.workers, 4)) if a.workers > 1 else None
    for inst, res in (ex.map(job, jobs) if ex else map(job, jobs)):
        for i, r in res.items():
            for (d, h), v in r.items():
                rows[i][(inst, d, h)] = v
        say(f"  {inst}: готово ({time.time() - t0:.0f} с)")
    if ex:
        ex.shutdown()

    first = lambda d: d < SPLIT
    second = lambda d: d >= SPLIT
    b1, b2, ball = score(rows[0], first), score(rows[0], second), score(rows[0], lambda d: True)
    say(f"\n{'вариант':44} {'1-я половина':>16} {'2-я половина':>16} {'вся валидация':>16}")
    for i, c in enumerate(cfgs):
        s1, s2, sa = score(rows[i], first), score(rows[i], second), score(rows[i], lambda d: True)
        say(f"{label(c):44} {s1:.4f} ({s1 - b1:+.4f}) {s2:.4f} ({s2 - b2:+.4f}) {sa:.4f} ({sa - ball:+.4f})")
    best = max(range(1, len(cfgs)), key=lambda i: score(rows[i], first))
    s2 = score(rows[best], second)
    days2 = sorted({d for (_, d, _) in rows[best] if second(d)})
    g = np.array([np.mean([rows[best][k] - rows[0][k] for k in rows[best] if k[1] == d]) for d in days2])
    rng = np.random.default_rng(0)
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    say(f"\nвыбран на 1-й половине: {label(cfgs[best])}")
    say(f"2-я половина (выбор её не видел): статический {b2:.4f} → {s2:.4f}  ({s2 - b2:+.4f}, "
        f"95% по дням [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]), "
        f"лучше в {int((g > 0).sum())} днях из {len(g)}")
    say("\nпо клеткам, 2-я половина (статический → выбранный):")
    for inst in TARGET_INSTRUMENTS:
        cells = []
        for h in HORIZONS:
            v0 = np.mean([v for (i2, d, hh), v in rows[0].items() if i2 == inst and hh == h and second(d)])
            v1 = np.mean([v for (i2, d, hh), v in rows[best].items() if i2 == inst and hh == h and second(d)])
            cells.append(f"{h} {v0:.4f} → {v1:.4f}")
        say(f"  {SHORT[inst]:5} " + "   ".join(cells))
    say(f"\nготово за {time.time() - t0:.0f} с")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
