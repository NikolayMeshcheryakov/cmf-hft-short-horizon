"""Режимы рынка (задание с лекции 08.11): разметка, качество по режимам, веса и масштаб ансамбля по режиму.
Только читает готовые прогнозы участников (experiment.py --save-preds) и базовый кэш — ничего не обучает.

Режим в момент t определяется ПРИЧИННО (только по данным до t), иначе его нельзя использовать в прогнозе:
  vol60  — волатильность за последние 60 с (признак vol_bps из базового кэша), терцили по инструменту;
  garch  — условная волатильность GARCH(1,1) по 10-секундным доходностям (признак ret_100), параметры
           оцениваются по дням внутренней проверки (май–июль), фильтр идёт по дню слева направо;
           терцили σ по инструменту.
Пороги терцилей — по дням внутренней проверки; на валидации те же числа.

Отчёт:
  1. Доли режимов и качество по режимам (корреляция внутри режима, средняя по дням) — ансамбль и каждый
     участник, валидация.
  2. Дни задним числом: дневная волатильность против дневного SCORE; недели; самые бурные и тихие дни.
  3. GARCH: параметры, устойчивость, связь с vol60.
  4. Масштаб прогноза по режиму (спокойно = 1, середина и буря — множитель g). Метрика — корреляция за
     весь день, поэтому смена относительной величины прогноза между режимами может её поднять.
  5. Веса ансамбля по режиму (свои веса участников для каждого режима, сетка с шагом 0.1, от весов ens).
  4 и 5: выбор на внутренней проверке (честная оценка — чёт/нечёт по дням), на валидации — только
  выбранный вариант, прирост с 95% интервалом бутстрепа по дням и по половинам валидации.

  py -3.13 regimes.py --weights results\\ens17_weights.json
"""
import argparse
import json
import os
import re
import time

import numpy as np

from cache import load_day
from common import HORIZONS, TARGET_INSTRUMENTS

CELLS = [(i, h) for i in TARGET_INSTRUMENTS for h in HORIZONS]
SHORT = {"BTCUSDT_PERP": "BTC", "ETHUSDT_PERP": "ETH", "SOLUSDT_PERP": "SOL", "1000PEPEUSDT_PERP": "PEPE"}
HS = {"y_500ms": "500ms", "y_2s": "2s", "y_8s": "8s"}
RNAMES = ("спокойно", "середина", "бурно")
DEFS = ("vol60", "garch")
G_GRID = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5])
STEP10 = 20            # 10 с = 20 точек сетки 500 мс


# ================================================================ данные
def val_name(m):
    return re.sub(r"^int(\d+)_", r"val\1_", m)


def load_scales(results, members):
    sc = {}
    for m in members:
        p = os.path.join(results, f"{m}_predstd.json")
        if not os.path.isfile(p):
            raise SystemExit(f"нет {p}")
        with open(p) as f:
            sc[m] = json.load(f)
    return sc


def day_list(preds_dir, inst):
    yd = os.path.join(preds_dir, "_y", inst)
    if not os.path.isdir(yd):
        raise SystemExit(f"нет {yd}")
    return sorted(f[:-4] for f in os.listdir(yd) if f.endswith(".npy"))


def load_rows(preds_dir, cache_dir, members, scales, inst, d):
    """→ Y (n×3), Z (3 × n × M — прогнозы, делённые на масштаб), vol (n), ret10 (n), rows (n) или None."""
    Y = np.load(os.path.join(preds_dir, "_y", inst, f"{d}.npy")).astype(np.float64)
    Z = np.zeros((3, len(Y), len(members)))
    for k, m in enumerate(members):
        P = np.load(os.path.join(preds_dir, m, inst, f"{d}.npy")).astype(np.float64)
        if P.shape != Y.shape:
            raise SystemExit(f"{m} {inst} {d}: размер прогнозов не совпадает с таргетом")
        for j, h in enumerate(HORIZONS):
            s = scales[m].get(inst, {}).get(h)
            Z[j, :, k] = np.nan_to_num(P[:, j]) / s if s else 0.0
    got = load_day(cache_dir, "base", inst, d, features=["vol_bps", "ret_100", "spread_bps"])
    if got is None:
        return None
    X, Yc, rows = got
    if len(rows) != len(Y):
        raise SystemExit(f"{inst} {d}: строк в кэше {len(rows)}, в прогнозах {len(Y)} — разные прореживания")
    return Y, Z, X[:, 0].astype(np.float64), X[:, 1].astype(np.float64), X[:, 2].astype(np.float64), rows


# ================================================================ GARCH(1,1)
try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False
                       # без numba — медленнее (GARCH по сетке минуты вместо секунд)
    def njit(*a, **k):
        return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]


@njit(cache=True)
def garch_filter(r, omega, alpha, beta, v0):
    """σ²_{k+1} = ω + α r_k² + β σ²_k; возвращает σ² ПОСЛЕ наблюдения r_k (известна в момент k)."""
    out = np.empty(len(r))
    v = v0
    for k in range(len(r)):
        v = omega + alpha * r[k] * r[k] + beta * v
        out[k] = v
    return out


def garch_fit(series):
    """MLE на сетке (α, β) с ω из целевой дисперсии; series — список массивов (по дням)."""
    allr = np.concatenate(series)
    var = float(np.mean(allr ** 2))
    best = (-np.inf, None)
    if not HAVE_NUMBA:                    # без numba: грубая сетка и каждый 3-й день
        series = series[::3] or series
    da, db = (0.02, 0.01) if HAVE_NUMBA else (0.04, 0.03)
    for a in np.arange(0.02, 0.31, da):
        for b in np.arange(0.60, 0.995, db):
            if a + b >= 0.999:
                continue
            om = var * (1 - a - b)
            ll = 0.0
            for r in series:
                v = np.empty(len(r))
                v[0] = var
                if len(r) > 1:
                    v[1:] = garch_filter(r[:-1], om, a, b, var)
                ll += -0.5 * np.sum(np.log(v) + r * r / v)
            if ll > best[0]:
                best = (ll, (om, a, b))
    om, a, b = best[1]
    return {"omega": om, "alpha": float(a), "beta": float(b), "var": var}


def ret10(rows, ret100):
    """10-секундные непересекающиеся доходности (б.п.) в точках, кратных 10 с, и их индексы."""
    k = np.where(rows % STEP10 == 0)[0]
    return k, np.nan_to_num(ret100[k])


def garch_sigma_rows(rows, ret100, par):
    """σ (б.п. за 10 с) в каждой строке: последнее значение фильтра в точке ≤ строки (причинно)."""
    k, r = ret10(rows, ret100)
    s = np.full(len(rows), np.sqrt(par["var"]))
    if len(k):
        v = np.sqrt(garch_filter(r, par["omega"], par["alpha"], par["beta"], par["var"]))
        idx = np.searchsorted(k, np.arange(len(rows)), "right") - 1
        s = np.where(idx >= 0, v[np.maximum(idx, 0)], s)
    return s


# ================================================================ статистики
class DayStats:
    """Достаточные статистики дня по режимам: n, Σz, Σzzᵀ, Σzy, а также Σy, Σy² по всем точкам."""

    def __init__(self, Z, y, lab, R=3):
        ok = np.isfinite(y)
        Z, y, lab = Z[ok], y[ok], lab[ok]
        M = Z.shape[1]
        self.n = np.zeros(R)
        self.s = np.zeros((R, M))
        self.zz = np.zeros((R, M, M))
        self.zy = np.zeros((R, M))
        for r in range(R):
            m = lab == r
            if m.any():
                zr = Z[m]
                self.n[r] = m.sum()
                self.s[r] = zr.sum(0)
                self.zz[r] = zr.T @ zr
                self.zy[r] = zr.T @ y[m]
        self.N = float(ok.sum())
        self.sy = float(y.sum())
        self.syy = float(y @ y)
        # для качества внутри режима
        self.ry = np.array([y[lab == r].sum() for r in range(R)])
        self.ryy = np.array([(y[lab == r] ** 2).sum() for r in range(R)])


def corr_full(W, st):
    """Дневная корреляция прогноза p_i = W[r(i)]·z_i (W: P × R × M) с y → (P,)."""
    N = st.N
    if N < 2:
        return np.zeros(W.shape[0])
    Sp = np.einsum("prm,rm->p", W, st.s)
    Spy = np.einsum("prm,rm->p", W, st.zy)
    Spp = np.einsum("prm,rmn,prn->p", W, st.zz, W)
    cov = Spy / N - Sp * st.sy / N ** 2
    vp = Spp / N - (Sp / N) ** 2
    vy = st.syy / N - (st.sy / N) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = cov / np.sqrt(vp * vy)
    return np.where((vp > 0) & (vy > 0), c, 0.0)


def corr_in_regime(w, st, r):
    """Корреляция внутри режима r (только его точки) для весов w (M) → число или NaN."""
    n = st.n[r]
    if n < 50:
        return np.nan
    Sp, Spy, Spp = w @ st.s[r], w @ st.zy[r], w @ st.zz[r] @ w
    cov = Spy / n - Sp * st.ry[r] / n ** 2
    vp = Spp / n - (Sp / n) ** 2
    vy = st.ryy[r] / n - (st.ry[r] / n) ** 2
    return cov / np.sqrt(vp * vy) if vp > 0 and vy > 0 else np.nan


# ================================================================ подбор
def simplex(M, step):
    import itertools
    k = int(round(1 / step))
    pts = [c for c in itertools.product(range(k + 1), repeat=M - 1) if sum(c) <= k]
    return np.array([list(c) + [k - sum(c)] for c in pts], float) / k


def _corr(Sp, Spy, Spp, st):
    N = st.N
    cov = Spy / N - Sp * st.sy / N ** 2
    vp = Spp / N - (Sp / N) ** 2
    vy = st.syy / N - (st.sy / N) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = cov / np.sqrt(vp * vy)
    return np.where((vp > 0) & (vy > 0) & (N >= 2), c, 0.0)


def fit_scale(days_st, w0, sel):
    """g для режимов 1 и 2 (режим 0 = 1) по сетке, максимизируя средний дневной SCORE на днях sel.
    Прогноз в режиме r = g_r · (w0·z): части суммы по режимам складываются, перекрёстных членов нет."""
    sts = [s for s, k in zip(days_st, sel) if k]
    if not sts:
        return np.stack([w0, w0, w0]), (1.0, 1.0)
    G1, G2 = np.meshgrid(G_GRID, G_GRID, indexing="ij")
    g1, g2 = G1.ravel(), G2.ravel()
    tot = np.zeros(len(g1))
    for st in sts:
        a = st.s @ w0                                    # R
        b = st.zy @ w0
        c = np.einsum("m,rmn,n->r", w0, st.zz, w0)
        Sp = a[0] + g1 * a[1] + g2 * a[2]
        Spy = b[0] + g1 * b[1] + g2 * b[2]
        Spp = c[0] + g1 ** 2 * c[1] + g2 ** 2 * c[2]
        tot += _corr(Sp, Spy, Spp, st)
    j = int(np.argmax(tot))
    return np.stack([w0, g1[j] * w0, g2[j] * w0]), (float(g1[j]), float(g2[j]))


def fit_regime_weights(days_st, w0, sel, grid, passes=2):
    """Свои веса на каждый режим: покоординатно по режимам, сетка simplex, старт — статические веса.
    Части суммы по режимам не пересекаются, поэтому при смене весов режима r остальные — константа."""
    sts = [s for s, k in zip(days_st, sel) if k]
    W = np.stack([w0, w0, w0]).astype(float)
    if not sts:
        return W
    for _ in range(passes):
        for r in range(3):
            tot = np.zeros(len(grid))
            for st in sts:
                Sp = Spy = Spp = 0.0
                for q in range(3):
                    if q != r:
                        Sp += W[q] @ st.s[q]
                        Spy += W[q] @ st.zy[q]
                        Spp += W[q] @ st.zz[q] @ W[q]
                Sp_c = grid @ st.s[r]
                Spy_c = grid @ st.zy[r]
                Spp_c = np.einsum("pm,pm->p", grid @ st.zz[r], grid)
                tot += _corr(Sp + Sp_c, Spy + Spy_c, Spp + Spp_c, st)
            W[r] = grid[int(np.argmax(tot))]
    return W


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x)
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join("results", "ens17_weights.json"))
    ap.add_argument("--preds-int", default=r"D:\hft\preds\internal")
    ap.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", default="2026-08-15", help="граница половин валидации (для отчёта)")
    ap.add_argument("--step", type=float, default=0.1, help="шаг сетки весов по режиму")
    ap.add_argument("--out", default=r"D:\hft\regimes_report.txt")
    ap.add_argument("--save", default=os.path.join("results", "regimes_choice.json"))
    a = ap.parse_args()
    t0 = time.time()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    with open(a.weights) as f:
        wj = json.load(f)
    mi = list(wj["members"])
    mv = [val_name(m) for m in mi]
    M = len(mi)
    W0 = {(i, h): np.array(wj["weights"][i][h], float) for i, h in CELLS}
    sc_i, sc_v = load_scales(a.results, mi), load_scales(a.results, mv)
    say(f"=== Режимы рынка. Веса: {a.weights}; участники (внутр.): {' '.join(mi)}")
    say(f"    валидация: {' '.join(mv)}")

    # ---------- пороги и GARCH: только по дням внутренней проверки (из базового кэша, без прогнозов)
    thr = {dfn: {} for dfn in DEFS}
    gpar = {}
    for inst in TARGET_INSTRUMENTS:
        vols, series, keep = [], [], []
        for d in day_list(a.preds_int, inst):
            got = load_day(a.cache_dir, "base", inst, d, features=["vol_bps", "ret_100"])
            if got is None:
                continue
            X, _, rows = got
            vols.append(X[:, 0].astype(np.float64))
            r100 = X[:, 1].astype(np.float64)
            series.append(ret10(rows, r100)[1])
            keep.append((rows, r100))
        if not vols:
            raise SystemExit(f"{inst}: нет базового кэша на днях внутренней проверки")
        v = np.concatenate(vols)
        thr["vol60"][inst] = np.quantile(v[v > 0], [1 / 3, 2 / 3])
        gpar[inst] = garch_fit([x for x in series if len(x) > 10])
        sig = np.concatenate([garch_sigma_rows(rows, r100, gpar[inst]) for rows, r100 in keep])
        thr["garch"][inst] = np.quantile(sig, [1 / 3, 2 / 3])
        say(f"  {SHORT[inst]}: пороги и GARCH по {len(vols)} дн. внутр. проверки ({time.time() - t0:.0f} с)")

    # ---------- статистики по дням (день за днём, в памяти только суммы)
    ST = {dfn: {s: {c: [] for c in CELLS} for s in ("int", "val")} for dfn in DEFS}
    DAYS = {s: {c: [] for c in CELLS} for s in ("int", "val")}
    DVOL = {s: {} for s in ("int", "val")}
    corr_vg = {}
    for setn, pdir, mem, sc in (("int", a.preds_int, mi, sc_i), ("val", a.preds_val, mv, sc_v)):
        for inst in TARGET_INSTRUMENTS:
            nd = 0
            for d in day_list(pdir, inst):
                got = load_rows(pdir, a.cache_dir, mem, sc, inst, d)
                if got is None:
                    say(f"  нет базового кэша: {inst} {d} — день пропущен")
                    continue
                Y, Z, vol, r100, spr, rows = got
                g = garch_sigma_rows(rows, r100, gpar[inst])
                labs = {"vol60": np.digitize(vol, thr["vol60"][inst]), "garch": np.digitize(g, thr["garch"][inst])}
                DVOL[setn][(inst, d)] = float(np.mean(vol))
                if setn == "val" and vol.std() > 0 and g.std() > 0:
                    corr_vg.setdefault(inst, []).append(np.corrcoef(vol, g)[0, 1])
                for j, h in enumerate(HORIZONS):
                    DAYS[setn][(inst, h)].append(d)
                    for dfn in DEFS:
                        ST[dfn][setn][(inst, h)].append(DayStats(Z[j], Y[:, j], labs[dfn]))
                nd += 1
            say(f"  {setn} {SHORT[inst]}: {nd} дн. ({time.time() - t0:.0f} с)")

    def score_static(setn, dfn, sel=None):
        """{cell: массив дневных корреляций} для статических весов."""
        out = {}
        for c in CELLS:
            W = np.stack([W0[c]] * 3)[None]
            out[c] = np.array([corr_full(W, s)[0] for s in ST[dfn][setn][c]])
        return out

    base_v = score_static("val", "vol60")
    base_i = score_static("int", "vol60")
    say(f"\nСтатический ансамбль: валидация {np.mean([base_v[c].mean() for c in CELLS]):.4f}, "
        f"внутр. проверка {np.mean([base_i[c].mean() for c in CELLS]):.4f}")

    # ---------- 1. качество по режимам (валидация)
    for dfn in DEFS:
        say(f"\n=== 1. Качество по режимам ({dfn}), валидация. Корреляция ВНУТРИ режима, средняя по дням")
        share = np.zeros(3)
        for c in CELLS:
            for s in ST[dfn]["val"][c]:
                share += s.n
        share /= share.sum()
        say("доли точек: " + "  ".join(f"{RNAMES[r]} {share[r]:.0%}" for r in range(3)))
        say(f"{'':22}" + "".join(f"{RNAMES[r] + ' ' + HS[h]:>17}" for r in range(3) for h in HORIZONS[::2]))
        rows_out = [("АНСАМБЛЬ", None)] + [(m, k) for k, m in enumerate(mv)]
        for name, k in rows_out:
            vals = []
            for r in range(3):
                for h in HORIZONS[::2]:
                    v = []
                    for inst in TARGET_INSTRUMENTS:
                        w = W0[(inst, h)] if k is None else np.eye(M)[k]
                        v.append(np.nanmean([corr_in_regime(w, s, r) for s in ST[dfn]["val"][(inst, h)]]))
                    vals.append(np.nanmean(v))
            say(f"{name:22}" + "".join(f"{x:17.4f}" for x in vals))
        say("(среднее по 4 инструментам; показаны горизонты 500 мс и 8 с)")

    # ---------- 2. дни задним числом
    say("\n=== 2. Дни задним числом (валидация): дневная волатильность (среднее vol60) и дневной SCORE")
    days_v = sorted({d for (_, d) in DVOL["val"]})
    dscore = {d: np.mean([base_v[c][DAYS["val"][c].index(d)] for c in CELLS if d in DAYS["val"][c]]) for d in days_v}
    dvol = {d: np.mean([DVOL["val"][(i, d)] / np.mean([DVOL["val"][k] for k in DVOL["val"] if k[0] == i])
                        for i in TARGET_INSTRUMENTS if (i, d) in DVOL["val"]]) for d in days_v}
    x, y = np.array([dvol[d] for d in days_v]), np.array([dscore[d] for d in days_v])
    say(f"корреляция по дням: волатильность дня ↔ SCORE дня = {np.corrcoef(x, y)[0, 1]:+.3f}  (дней {len(days_v)})")
    import datetime as dt
    wk = {}
    for d in days_v:
        w = dt.date.fromisoformat(d).isocalendar()[1]
        wk.setdefault(w, []).append(d)
    say(f"{'неделя':>7} {'дней':>5} {'волат. (отн.)':>14} {'SCORE':>8}")
    for w in sorted(wk):
        say(f"{w:7d} {len(wk[w]):5d} {np.mean([dvol[d] for d in wk[w]]):14.2f} {np.mean([dscore[d] for d in wk[w]]):8.4f}")
    srt = sorted(days_v, key=lambda d: dvol[d])
    say("самые тихие дни:  " + ", ".join(f"{d} ({dvol[d]:.2f}; {dscore[d]:.3f})" for d in srt[:5]))
    say("самые бурные дни: " + ", ".join(f"{d} ({dvol[d]:.2f}; {dscore[d]:.3f})" for d in srt[-5:]))
    wd = {"будни": [d for d in days_v if dt.date.fromisoformat(d).weekday() < 5],
          "выходные": [d for d in days_v if dt.date.fromisoformat(d).weekday() >= 5]}
    say("  ".join(f"{k}: SCORE {np.mean([dscore[d] for d in v]):.4f}, волат. {np.mean([dvol[d] for d in v]):.2f} ({len(v)} дн.)"
                  for k, v in wd.items() if v))

    # ---------- 3. GARCH
    say("\n=== 3. GARCH(1,1) на 10-секундных доходностях (оценка по внутренней проверке)")
    say(f"{'':6} {'alpha':>7} {'beta':>7} {'a+b':>7} {'полураспад':>11} {'corr(σ, vol60) на валид.':>26}")
    for inst in TARGET_INSTRUMENTS:
        p = gpar[inst]
        pers = p["alpha"] + p["beta"]
        hl = np.log(0.5) / np.log(pers) * 10 / 60 if pers < 1 else np.inf
        say(f"{SHORT[inst]:6} {p['alpha']:7.2f} {p['beta']:7.2f} {pers:7.3f} {hl:9.1f} мин "
            f"{np.nanmean(corr_vg.get(inst, [np.nan])):26.3f}")

    # ---------- 4 и 5. масштаб и веса по режиму
    grid = simplex(M, a.step)
    say(f"\n=== 4–5. Масштаб и веса ансамбля по режиму. Выбор на внутренней проверке, оценка на валидации."
        f" Сетка весов: шаг {a.step}, {len(grid):,} вариантов")
    choice = {"weights": a.weights, "members": mi, "thresholds": {}, "garch": gpar, "variants": {}}
    for dfn in DEFS:
        choice["thresholds"][dfn] = {i: thr[dfn][i].tolist() for i in TARGET_INSTRUMENTS}
    results = {}
    for dfn in DEFS:
        for kind in ("scale", "weights"):
            tt = time.time()
            Wc, Wc_even, Wc_odd, gs = {}, {}, {}, {}
            for c in CELLS:
                sts = ST[dfn]["int"][c]
                nd = len(sts)
                ev = np.arange(nd) % 2 == 0
                if kind == "scale":
                    Wc[c], gs[c] = fit_scale(sts, W0[c], np.ones(nd, bool))
                    Wc_even[c], _ = fit_scale(sts, W0[c], ev)
                    Wc_odd[c], _ = fit_scale(sts, W0[c], ~ev)
                else:
                    Wc[c] = fit_regime_weights(sts, W0[c], np.ones(nd, bool), grid)
                    Wc_even[c] = fit_regime_weights(sts, W0[c], ev, grid)
                    Wc_odd[c] = fit_regime_weights(sts, W0[c], ~ev, grid)
            # честная оценка на внутренней: веса с чётных дней — на нечётных и наоборот
            hon = []
            for c in CELLS:
                sts = ST[dfn]["int"][c]
                r = [corr_full(Wc_odd[c][None] if k % 2 == 0 else Wc_even[c][None], s)[0] for k, s in enumerate(sts)]
                hon.append(np.mean(r))
            hon_base = np.mean([base_i[c].mean() for c in CELLS])
            # валидация
            per_day = {}
            cells_new = {}
            for c in CELLS:
                v = np.array([corr_full(Wc[c][None], s)[0] for s in ST[dfn]["val"][c]])
                cells_new[c] = v
                for d, x1, x0 in zip(DAYS["val"][c], v, base_v[c]):
                    per_day.setdefault(d, []).append(x1 - x0)
            dd = sorted(per_day)
            gain = np.array([np.mean(per_day[d]) for d in dd])
            lo, hi = boot_ci(gain)
            s_new = np.mean([cells_new[c].mean() for c in CELLS])
            s_old = np.mean([base_v[c].mean() for c in CELLS])
            h1 = np.mean([g for d, g in zip(dd, gain) if d < a.split])
            h2 = np.mean([g for d, g in zip(dd, gain) if d >= a.split])
            key = f"{dfn}_{kind}"
            results[key] = (np.mean(hon) - hon_base, s_new - s_old, lo, hi)
            say(f"\n--- {dfn}, {'масштаб по режиму' if kind == 'scale' else 'веса по режиму'}  "
                f"({time.time() - tt:.0f} с)")
            say(f"  внутр. проверка честно (чёт/нечёт): {np.mean(hon):.4f} против {hon_base:.4f} → {np.mean(hon) - hon_base:+.4f}")
            say(f"  ВАЛИДАЦИЯ: {s_new:.4f} против {s_old:.4f} → {s_new - s_old:+.4f} "
                f"(95% по дням: {lo:+.4f} … {hi:+.4f}); лучше в {np.mean(gain > 0):.0%} дней; "
                f"половины {h1:+.4f} / {h2:+.4f}")
            for h in HORIZONS:
                say(f"    {HS[h]:6}" + "  ".join(
                    f"{SHORT[i]} {cells_new[(i, h)].mean() - base_v[(i, h)].mean():+.4f}" for i in TARGET_INSTRUMENTS))
            if kind == "scale":
                say("  множители (середина / бурно), спокойно = 1:")
                for h in HORIZONS:
                    say(f"    {HS[h]:6}" + "  ".join(f"{SHORT[i]} {gs[(i, h)][0]:.2f}/{gs[(i, h)][1]:.2f}"
                                                     for i in TARGET_INSTRUMENTS))
            choice["variants"][key] = {i: {h: Wc[(i, h)].tolist() for h in HORIZONS} for i in TARGET_INSTRUMENTS}

    say("\n=== СВОДКА (прирост к статическому ансамблю)")
    say(f"{'вариант':22} {'внутр. честно':>14} {'валидация':>10} {'95% по дням':>22}")
    for k, (hi_, gv, lo, hi) in results.items():
        say(f"{k:22} {hi_:+14.4f} {gv:+10.4f} {lo:+10.4f} … {hi:+.4f}")
    best = max(results, key=lambda k: results[k][0])
    say(f"по внутренней проверке лучший: {best} → на валидации {results[best][1]:+.4f} "
        f"[{results[best][2]:+.4f}, {results[best][3]:+.4f}]")
    choice["best_by_internal"] = best
    os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
    with open(a.save, "w") as f:
        json.dump(choice, f, indent=1, default=float)
    say(f"записано: {a.save};  всего {time.time() - t0:.0f} с")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"отчёт: {a.out}")


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
