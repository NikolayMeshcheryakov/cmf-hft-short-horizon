"""Оценка файла сложения ансамбля (blend) для autoresearch_blend.py. Файл сложения — две функции:
    fit(items) -> params            items: список словарей дней-инструментов (с таргетом y)
    predict(params, Z, ctx, inst, dt) -> (T, 3)   итоговый прогноз трёх горизонтов
Z — прогнозы участников ансамбля (T, M, 3), каждый поделён на свой масштаб (как в ensemble.py);
ctx — причинные признаки обстановки (T, C), их считаем мы (не файл сложения); dt — секунд между строками.

Команды:
  build  — собрать кэш внутренней проверки (01.05–14.07, каждая 5-я точка, dt = 2.5 с) из D:\\hft\\preds\\internal
  fold   — один прогон в отдельном процессе: fit на одних днях, predict на других → корреляции по дням и клеткам
  score  — полная оценка файла: проверка (причинность, чистота predict, скорость) + 3 прогона (2 половины дней
           отбора и ограждение) — каждый в своём процессе, чтобы между прогонами ничего не переносилось
  valid  — fit на всех днях внутренней проверки, predict на валидации (полная сетка, dt = 0.5 с) — только для итога

Дни внутренней проверки (D): каждый 3-й (2, 5, 8, …) — ОГРАЖДЕНИЕ G, модель его не видит; остальные — дни отбора S.
Оценка отбора = честная по половинам S: fit на чётных → predict нечётных и наоборот.

Признаки обстановки ctx (все — только из прошлого: доходность горизонта h за точку s известна в момент
s + h + 10 мс, поэтому берём её со сдвигом ceil((h + 10 мс) / dt) строк):
  0 tod      время суток, доля дня (0..1)
  1 dow      день недели / 6 (пн = 0)
  2 rv_1m    волатильность: корень EWMA квадрата прошлой 0.5-с доходности, полураспад 60 с
  3 rv_30m   то же, полураспад 30 мин
  4 rv_ratio rv_1m / rv_30m (без масштаба)
  5 rv_day   корень среднего квадрата прошлой 0.5-с доходности с начала дня
  6 ret8_past прошлая 8-с доходность (последняя известная)
  7 ret8_ewm  EWMA прошлой 8-с доходности, полураспад 60 с (тренд)
"""
import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import HORIZONS, TARGET_INSTRUMENTS          # noqa: E402

CTX = ["tod", "dow", "rv_1m", "rv_30m", "rv_ratio", "rv_day", "ret8_past", "ret8_ewm"]
HSEC = [0.5, 2.0, 8.0]
NI = 4


# ---------------------------------------------------------------- признаки обстановки (наши, причинные)
def ewm(x, dt, hl):
    """EWMA слева направо, полураспад hl секунд. x (T,) → (T,)."""
    a = 1.0 - 0.5 ** (dt / hl)
    try:
        from scipy.signal import lfilter
        zi = np.array([(1 - a) * x[0]])
        return lfilter([a], [1, -(1 - a)], x, zi=zi)[0]
    except ImportError:
        out = np.empty_like(x)
        s = x[0]
        for t in range(len(x)):
            s = s + a * (x[t] - s)
            out[t] = s
        return out


def lagged(v, k):
    out = np.zeros_like(v)
    if k < len(v):
        out[k:] = v[:len(v) - k]
    return out


def make_ctx(Y, day, dt):
    """Y (T, 3) таргет дня (NaN — нет) → ctx (T, 8) float32; используется только прошлое."""
    T = len(Y)
    y = np.nan_to_num(Y.astype(np.float64), nan=0.0)
    k0 = math.ceil((HSEC[0] + 0.01) / dt)
    k2 = math.ceil((HSEC[2] + 0.01) / dt)
    r = lagged(y[:, 0], k0)
    r8 = lagged(y[:, 2], k2)
    tod = (np.arange(T) * dt) / 86400.0
    dow = np.full(T, time.strptime(day, "%Y-%m-%d").tm_wday / 6.0)
    rv1 = np.sqrt(np.maximum(ewm(r * r, dt, 60.0), 0))
    rv30 = np.sqrt(np.maximum(ewm(r * r, dt, 1800.0), 0))
    with np.errstate(all="ignore"):
        ratio = np.where(rv30 > 0, rv1 / rv30, 1.0)
        rvd = np.sqrt(np.cumsum(r * r) / np.arange(1, T + 1))
    c = np.column_stack([tod, dow, rv1, rv30, ratio, rvd, r8, ewm(r8, dt, 60.0)])
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_members(path):
    wj = json.load(open(path, encoding="utf-8"))
    return wj["members"]


def val_name(m):
    """int21_gru4o6 → val21_gru4o6, int22a_lgbm → val22a_lgbm (так их называют прогоны на валидации)."""
    return re.sub(r"^int(\d+[a-z]?)_", r"val\1_", m)


def all_members(a, days):
    """Все модели из папки прогнозов внутренней проверки, у которых есть прогнозы за все дни, масштаб и
    прогнозы на валидации (без них итоговую валидацию не посчитать)."""
    out = []
    for m in sorted(os.listdir(a.preds_int)):
        if m.startswith("_") or not os.path.isdir(os.path.join(a.preds_int, m)):
            continue
        why = ""
        if not os.path.isfile(os.path.join(a.results, f"{m}_predstd.json")):
            why = "нет масштаба (predstd)"
        elif not os.path.isdir(os.path.join(a.preds_val, val_name(m))):
            why = f"нет прогнозов на валидации ({val_name(m)})"
        elif not os.path.isfile(os.path.join(a.results, f"{val_name(m)}_predstd.json")):
            why = f"нет масштаба {val_name(m)}"
        else:
            for inst in TARGET_INSTRUMENTS:
                have = set(f[:-4] for f in os.listdir(os.path.join(a.preds_int, m, inst))) \
                    if os.path.isdir(os.path.join(a.preds_int, m, inst)) else set()
                need = set(d for d in days if os.path.isfile(os.path.join(a.preds_int, "_y", inst, f"{d}.npy")))
                if need - have:
                    why = f"{inst}: нет прогнозов за {len(need - have)} дн."
                    break
        if why:
            print(f"  пропускаю {m}: {why}")
        else:
            out.append(m)
    return out


def scale_of(results, m):
    p = os.path.join(results, f"{m}_predstd.json")
    if not os.path.isfile(p):
        raise SystemExit(f"нет {p}")
    return json.load(open(p))


def day_inputs(preds_dir, members, scales, inst, d):
    """→ (Z (T, M, 3) float32, Y (T, 3) float32) или None, если таргета нет."""
    yp = os.path.join(preds_dir, "_y", inst, f"{d}.npy")
    if not os.path.isfile(yp):
        return None
    Y = np.load(yp).astype(np.float32)
    Z = np.zeros((len(Y), len(members), 3), np.float32)
    for k, m in enumerate(members):
        pp = os.path.join(preds_dir, m, inst, f"{d}.npy")
        if not os.path.isfile(pp):
            raise SystemExit(f"нет прогноза {m} {inst} {d} в {preds_dir}")
        P = np.nan_to_num(np.load(pp).astype(np.float64))
        if P.shape != Y.shape:
            raise SystemExit(f"{m} {inst} {d}: размер прогноза {P.shape} не совпадает с таргетом {Y.shape}")
        for j, h in enumerate(HORIZONS):
            s = scales[m].get(inst, {}).get(h)
            Z[:, k, j] = P[:, j] / s if s else 0.0
    return Z, Y


# ---------------------------------------------------------------- кэш внутренней проверки
def cmd_build(a):
    days = sorted(set(f[:-4] for inst in TARGET_INSTRUMENTS
                      for f in os.listdir(os.path.join(a.preds_int, "_y", inst)) if f.endswith(".npy")))
    if a.members == "all":
        members = all_members(a, days)
    elif a.members:
        members = [m.strip() for m in a.members.split(",") if m.strip()]
    else:
        members = load_members(a.weights)
    if len(members) < 2:
        raise SystemExit(f"участников {len(members)} — мало")
    scales = {m: scale_of(a.results, m) for m in members}
    T = None
    for d in days:
        for inst in TARGET_INSTRUMENTS:
            yp = os.path.join(a.preds_int, "_y", inst, f"{d}.npy")
            if os.path.isfile(yp):
                T = len(np.load(yp, mmap_mode="r"))
                break
        if T:
            break
    D, M = len(days), len(members)
    dt = 86400.0 / T
    os.makedirs(a.cache, exist_ok=True)
    Zm = np.lib.format.open_memmap(os.path.join(a.cache, "Z.npy"), "w+", np.float32, (D, NI, T, M, 3))
    Ym = np.lib.format.open_memmap(os.path.join(a.cache, "Y.npy"), "w+", np.float32, (D, NI, T, 3))
    Cm = np.lib.format.open_memmap(os.path.join(a.cache, "C.npy"), "w+", np.float32, (D, NI, T, len(CTX)))
    pres = np.zeros((D, NI), bool)
    t0 = time.time()
    for di, d in enumerate(days):
        for q, inst in enumerate(TARGET_INSTRUMENTS):
            r = day_inputs(a.preds_int, members, scales, inst, d)
            if r is None:
                Ym[di, q] = np.nan
                continue
            Z, Y = r
            if len(Y) != T:
                raise SystemExit(f"{inst} {d}: {len(Y)} строк, а у других дней {T}")
            Zm[di, q], Ym[di, q], Cm[di, q] = Z, Y, make_ctx(Y, d, dt)
            pres[di, q] = True
        if di % 10 == 0:
            print(f"  {di + 1}/{D} дней  {time.time() - t0:.0f} с", flush=True)
    Zm.flush(); Ym.flush(); Cm.flush()
    meta = {"members": members, "days": days, "T": T, "dt": dt, "ctx": CTX, "pres": pres.tolist(),
            "source": "all" if a.members == "all" else (a.members or os.path.abspath(a.weights))}
    json.dump(meta, open(os.path.join(a.cache, "meta.json"), "w", encoding="utf-8"), indent=1)
    print(f"кэш готов: {D} дней × 4 инструмента × {T} строк (dt {dt:.1f} с), участников {M}: {', '.join(members)}")


def open_cache(cache):
    meta = json.load(open(os.path.join(cache, "meta.json"), encoding="utf-8"))
    Z = np.load(os.path.join(cache, "Z.npy"), mmap_mode="r")
    Y = np.load(os.path.join(cache, "Y.npy"), mmap_mode="r")
    C = np.load(os.path.join(cache, "C.npy"), mmap_mode="r")
    return meta, Z, Y, C


def split_days(D):
    G = [d for d in range(D) if d % 3 == 2]
    S = [d for d in range(D) if d % 3 != 2]
    return S[0::2], S[1::2], G


def items_of(meta, Z, Y, C, idx, with_y=True):
    pres = np.array(meta["pres"])
    out = []
    for di in idx:
        for q in range(NI):
            if pres[di, q]:
                it = {"day": meta["days"][di], "inst": q, "Z": np.asarray(Z[di, q]), "ctx": np.asarray(C[di, q]),
                      "dt": meta["dt"]}
                if with_y:
                    it["y"] = np.asarray(Y[di, q])
                out.append(it)
    return out


def load_blend(path):
    spec = importlib.util.spec_from_file_location("blend_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for f in ("fit", "predict"):
        if not callable(getattr(mod, f, None)):
            raise RuntimeError(f"the file has no function {f}")
    return mod


def corr(p, y):
    p = np.nan_to_num(np.asarray(p, np.float64), nan=0.0)
    m = np.isfinite(y)
    pp, yy = p[m], np.asarray(y, np.float64)[m]
    if len(yy) < 2 or pp.std() == 0 or yy.std() == 0:
        return 0.0
    return float(np.corrcoef(pp, yy)[0, 1])


def run_pred(mod, params, it):
    P = np.asarray(mod.predict(params, it["Z"], it["ctx"], it["inst"], it["dt"]), dtype=np.float64)
    if P.shape != (len(it["Z"]), 3):
        raise RuntimeError(f"predict returned shape {P.shape}, expected ({len(it['Z'])}, 3)")
    if not np.isfinite(P).all():
        raise RuntimeError("predict returned NaN/inf")
    return P


# ---------------------------------------------------------------- один прогон (отдельный процесс)
def cmd_fold(a):
    meta, Z, Y, C = open_cache(a.cache)
    fd = [int(x) for x in a.fit_days.split(",")]
    pd_ = [int(x) for x in a.pred_days.split(",")]
    mod = load_blend(a.blend)
    t0 = time.time()
    params = mod.fit(items_of(meta, Z, Y, C, fd))
    tf = time.time() - t0
    cells = np.full((len(pd_), NI, 3), np.nan)
    t1 = time.time()
    for it in items_of(meta, Z, Y, C, pd_):
        P = run_pred(mod, params, it)
        di = pd_.index(meta["days"].index(it["day"]))
        for j in range(3):
            cells[di, it["inst"], j] = corr(P[:, j], it["y"][:, j])
    json.dump({"cells": np.where(np.isfinite(cells), cells, -9).tolist(), "fit_s": tf, "pred_s": time.time() - t1},
              open(a.out, "w"))


# ---------------------------------------------------------------- проверка файла (отдельный процесс)
def cmd_check(a):
    """Причинность predict (порча строк ≥ T0 не меняет выход до T0), чистота (тот же вход → тот же выход,
    между вызовами ничего не копится), форма/конечность, скорость на полном дне (172 800 строк)."""
    meta, Z, Y, C = open_cache(a.cache)
    D = len(meta["days"])
    mod = load_blend(a.blend)
    res = {"ok": False}
    try:
        t0 = time.time()
        params = mod.fit(items_of(meta, Z, Y, C, list(range(0, min(D, 12), 3))))
        res["fit_s_small"] = round(time.time() - t0, 1)
        its = items_of(meta, Z, Y, C, [1, D - 2], with_y=False)[:3]
        rng = np.random.default_rng(7)
        for it in its:
            P0 = run_pred(mod, params, it)
            P2 = run_pred(mod, params, it)
            if float(np.abs(P2 - P0).max()) > 1e-6 * (1 + float(np.abs(P0).max())):
                raise RuntimeError("predict is not pure: the same input gave a different output on the second call "
                                   "(no state between calls, no randomness)")
            T = len(it["Z"])
            for T0 in (T // 3, T // 2 + 7, T - 50):
                b = dict(it)
                b["Z"] = it["Z"].copy()
                b["ctx"] = it["ctx"].copy()
                b["Z"][T0:] = b["Z"][T0:] * 3 + rng.normal(size=b["Z"][T0:].shape).astype(np.float32) * 2
                b["ctx"][T0:] = b["ctx"][T0:] * 3 + rng.normal(size=b["ctx"][T0:].shape).astype(np.float32)
                P1 = run_pred(mod, params, b)
                dev = float(np.abs(P1[:T0] - P0[:T0]).max())
                if dev > 1e-6 * (1 + float(np.abs(P0[:T0]).max())):
                    raise RuntimeError(f"LOOK-AHEAD: changing rows >= {T0} changed the output at rows < {T0} "
                                       f"(max diff {dev:.3g}). predict must use only rows <= t (no statistics over "
                                       f"the whole day, no reverse/centered filters, no shifts backwards).")
        big = dict(its[0])
        reps = int(math.ceil(172800 / len(big["Z"])))
        big["Z"] = np.tile(big["Z"], (reps, 1, 1))[:172800]
        big["ctx"] = np.tile(big["ctx"], (reps, 1))[:172800]
        big["dt"] = 0.5
        t1 = time.time()
        run_pred(mod, params, big)
        res["pred_full_day_s"] = round(time.time() - t1, 2)
        if res["pred_full_day_s"] > a.max_pred_s:
            raise RuntimeError(f"too slow: predict on one full day (172,800 rows) took {res['pred_full_day_s']} s "
                               f"(limit {a.max_pred_s} s); vectorise with numpy")
        res["ok"] = True
    except Exception as e:                                  # noqa: BLE001 — текст ошибки читает модель
        res["error"] = f"{type(e).__name__}: {e}"[:900]
    print(json.dumps(res))


def run_sub(args, timeout):
    r = subprocess.run([sys.executable, os.path.abspath(__file__)] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return r


def score_cells(cells):
    arr = np.array(cells, float)
    arr[arr == -9] = np.nan
    with np.errstate(all="ignore"):
        return float(np.nanmean(np.nanmean(arr, 0))), np.nanmean(arr.reshape(len(arr), -1), 1)


def cmd_score(a):
    """→ JSON: ok, error, cv (оценка на днях отбора), cv_days (по дням), guard, guard_days, секунды."""
    meta, _, _, _ = open_cache(a.cache)
    D = len(meta["days"])
    A, B, G = split_days(D)
    out = {"ok": False}
    t0 = time.time()
    try:
        r = run_sub(["check", "--blend", a.blend, "--cache", a.cache, "--max-pred-s", str(a.max_pred_s)], a.timeout)
        js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if not js:
            raise RuntimeError("check crashed: " + (r.stderr or r.stdout)[-800:])
        ck = json.loads(js[-1])
        out.update({k: v for k, v in ck.items() if k != "ok"})
        if not ck.get("ok"):
            raise RuntimeError(ck.get("error", "check failed"))
        folds = {}
        tmp = os.path.join(a.cache, f"fold_{os.getpid()}")
        for name, fd, pd_ in (("cv0", A, B), ("cv1", B, A), ("guard", A + B, G)):
            fo = f"{tmp}_{name}.json"
            r = run_sub(["fold", "--blend", a.blend, "--cache", a.cache, "--fit-days", ",".join(map(str, fd)),
                         "--pred-days", ",".join(map(str, pd_)), "--out", fo], a.timeout)
            if r.returncode != 0 or not os.path.isfile(fo):
                tail = (r.stderr or r.stdout).strip().splitlines()[-8:]
                raise RuntimeError(f"{name} crashed: " + " / ".join(tail)[-800:])
            folds[name] = json.load(open(fo))
            os.remove(fo)
        S = sorted(A + B)
        cells = np.full((len(S), NI, 3), -9.0)
        for name, pd_ in (("cv0", B), ("cv1", A)):
            for k, di in enumerate(pd_):
                cells[S.index(di)] = folds[name]["cells"][k]
        cv, cv_days = score_cells(cells.tolist())
        gd, g_days = score_cells(folds["guard"]["cells"])
        out.update(ok=True, cv=cv, cv_days=np.nan_to_num(cv_days).tolist(), guard=gd,
                   guard_days=np.nan_to_num(g_days).tolist(),
                   cv_cells=np.nanmean(np.where(cells == -9, np.nan, cells), 0).round(5).tolist(),
                   fit_s=round(max(f["fit_s"] for f in folds.values()), 1))
    except subprocess.TimeoutExpired:
        out["error"] = f"time limit: one step took longer than {a.timeout} s"
    except Exception as e:                                  # noqa: BLE001
        out["error"] = str(e)[:900]
    out["sec"] = round(time.time() - t0, 1)
    print(json.dumps(out))


# ---------------------------------------------------------------- валидация (только итог)
def cmd_valid(a):
    meta, Z, Y, C = open_cache(a.cache)
    members = meta["members"]
    vmem = [val_name(m) for m in members]
    scales = {m: scale_of(a.results, m) for m in vmem}
    days = sorted(set(f[:-4] for inst in TARGET_INSTRUMENTS
                      for f in os.listdir(os.path.join(a.preds_val, "_y", inst)) if f.endswith(".npy")))
    res = {}
    for bf in a.blend:
        mod = load_blend(bf)
        params = mod.fit(items_of(meta, Z, Y, C, list(range(len(meta["days"])))))
        cells = np.full((len(days), NI, 3), np.nan)
        for di, d in enumerate(days):
            for q, inst in enumerate(TARGET_INSTRUMENTS):
                r = day_inputs(a.preds_val, vmem, scales, inst, d)
                if r is None:
                    continue
                Zv, Yv = r
                dt = 86400.0 / len(Yv)
                P = run_pred(mod, params, {"Z": Zv, "ctx": make_ctx(Yv, d, dt), "inst": q, "dt": dt})
                for j in range(3):
                    cells[di, q, j] = corr(P[:, j], Yv[:, j])
        with np.errstate(all="ignore"):
            per = np.nanmean(cells, 0)
        res[bf] = {"score": float(np.nanmean(per)), "cells": per.round(4).tolist(), "days": len(days)}
        print(f"ВАЛИДАЦИЯ {os.path.basename(bf)}: {res[bf]['score']:.4f}  ({len(days)} дней; участники {', '.join(vmem)})")
        for q, inst in enumerate(TARGET_INSTRUMENTS):
            print(f"  {inst:20} " + "  ".join(f"{h} {per[q, j]:.4f}" for j, h in enumerate(HORIZONS)))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--weights", default=r"results\ens38b_weights.json")
    b.add_argument("--preds-int", default=r"D:\hft\preds\internal")
    b.add_argument("--results", default="results")
    b.add_argument("--cache", default=r"D:\hft\blend_cache")
    b.add_argument("--members", default="", help="all — все модели с прогнозами; или список через запятую; пусто — из --weights")
    b.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    for name in ("fold", "check", "score"):
        p = sub.add_parser(name)
        p.add_argument("--blend", required=True)
        p.add_argument("--cache", default=r"D:\hft\blend_cache")
        p.add_argument("--max-pred-s", type=float, default=5.0)
        p.add_argument("--timeout", type=int, default=900)
        if name == "fold":
            p.add_argument("--fit-days", required=True)
            p.add_argument("--pred-days", required=True)
            p.add_argument("--out", required=True)
    v = sub.add_parser("valid")
    v.add_argument("--blend", nargs="+", required=True)
    v.add_argument("--cache", default=r"D:\hft\blend_cache")
    v.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    v.add_argument("--results", default="results")
    v.add_argument("--out", default="")
    a = ap.parse_args()
    {"build": cmd_build, "fold": cmd_fold, "check": cmd_check, "score": cmd_score, "valid": cmd_valid}[a.cmd](a)


if __name__ == "__main__":
    main()
