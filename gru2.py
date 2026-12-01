"""GRU v2 — рекуррентная сеть на полном шаге 500 мс с состоянием через весь день (по схеме, которая
у С. Мурылева дала 0.2443 одной сетью). Наш прежний GRU (gru.py) шёл с шагом 2.5 с, 1 слой × 64, Huber.

Сеть (одна на 4 инструмента и 3 горизонта): вход = признаки base+v2+v3+v4 (те же, что у LightGBM, без
--drop) + one-hot инструмента → Linear → 256 (ReLU) → GRU 256 → GRU 256 → Linear → 3 горизонта;
параллельно обход Linear вход → 3; выходы складываются. Состояние идёт с начала дня до конца
(в начале дня — ноль), поэтому прогноз в t зависит только от признаков в моменты ≤ t.

Лосс: ½·MSE (таргет / std по инструменту и горизонту) + ½·L_ρ, где L_ρ = −среднее по (день, горизонт)
корреляции Пирсона за день ДО текущего момента (накопленные суммы; градиент только через текущий кусок),
умноженной на n/m (строк до сих пор / строк в куске) — иначе вклад куска в конце дня затухает.
Обучение кусками по --chunk шагов (TBPTT), все дни трейна идут параллельно (батч = дни × инструменты).

Данные. В кэше дни трейна прорежены (каждая 5-я точка), а сети нужен каждый шаг — поэтому признаки дней
трейна считаются заново на полной сетке тем же кодом признаков (cache.block_compute), нормируются
(обрезка по квантилям 0.1%/99.9% и стандартизация по инструменту — статистики по прореженному кэшу трейна)
и хранятся в float16 в --work. Дни валидации берутся из кэша (там полная сетка).

Протокол — как у остальных моделей:
  --stage int: учим на последних --train-days днях до 30.04, раннюю остановку выбираем на каждом 3-м дне
               внутренней проверки (01.05–14.07); прогноз на всех её днях (каждая 5-я точка, как у других)
               → D:\\hft\\preds\\internal\\int19_gru2 (для весов ансамбля);
  --stage val: учим на последних --train-days днях до 14.07 ровно столько эпох, сколько выбрано на int;
               прогноз на валидации → D:\\hft\\preds\\valid\\val19_gru2.
Масштаб прогноза (results/<имя>_predstd.json) — std прогноза на последних днях трейна.

  py -3.13 gru2.py --stage int
  py -3.13 gru2.py --stage val
"""
import argparse
import datetime as dt
import json
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

from cache import NO_CLIP, TRAIN, VALID, block_compute, cached_names, load_day, parts
from common import HORIZONS, TARGET_INSTRUMENTS, dates, load_clip
from metric import day_corr, load_targets

INTERNAL_VALID = ("2026-05-01", "2026-07-14")
T = 172_800
DEFAULT_DROP = ["basis_bps", "basis_dev", "dbasis_5", "dbasis_20", "spot_ret_5", "spot_ret_20", "spot_imb1"]
Z_CLIP = 8.0
DELAY_MS, MAX_H_MS = 10, 8000


# ================================================================ признаки на полной сетке
def clip_y32(Y32, inst, clip):
    """Таргет как в experiment.py: float32 из кэша → обрезка в float64 → float32 (для сверки с _y)."""
    out = np.empty(Y32.shape, np.float64)
    for j, h in enumerate(HORIZONS):
        out[:, j] = np.clip(Y32[:, j].astype(np.float64), *clip[(inst, h)])
    return out.astype(np.float32)


def normalize(X, st):
    X = np.clip(X.astype(np.float64), st["lo"], st["hi"])
    X = (X - st["mu"]) / st["sd"]
    return np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -Z_CLIP, Z_CLIP).astype(np.float16)


def full_features(data_dir, block, inst, d, idx):
    cache = {}
    Xs = []
    for b in parts(block):
        f = block_compute(b)
        try:
            Xs.append(f(data_dir, inst, d, cache))
        except TypeError:
            Xs.append(f(data_dir, inst, d))
    X = np.hstack(Xs)
    if X.shape[0] != T:
        raise ValueError(f"{inst} {d}: признаков {X.shape[0]} строк, ожидалось {T}")
    return X[:, idx]


def targets32(data_dir, inst, d, clip):
    ys = load_targets(data_dir, inst, d, NO_CLIP)
    if ys is None:
        return None
    Y32 = np.column_stack([ys[h] for h in HORIZONS]).astype(np.float32)
    return clip_y32(Y32, inst, clip)


def build_job(job):
    """Посчитать день на полной сетке и сохранить (X float16 нормированные, Y float32 обрезанные)."""
    data_dir, block, inst, d, idx, st, clip, out = job
    if os.path.isfile(out):
        return inst, d, "есть"
    Y = targets32(data_dir, inst, d, clip)
    if Y is None:
        return inst, d, "нет таргетов"
    try:
        X = normalize(full_features(data_dir, block, inst, d, idx), st)
    except Exception as e:                                   # день без данных — пропускаем
        return inst, d, f"ошибка: {e}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, X=X, Y=Y)
    os.replace(tmp, out)
    return inst, d, "ok"


def feat_job(job):
    """То же, но без сохранения (для дней, где нужен только прогноз)."""
    data_dir, block, inst, d, idx, st, clip = job
    Y = targets32(data_dir, inst, d, clip)
    if Y is None:
        return inst, d, None, None
    try:
        X = normalize(full_features(data_dir, block, inst, d, idx), st)
    except Exception:
        return inst, d, None, None
    return inst, d, X, Y


# ================================================================ сеть
def make_net(nin, hidden, layers):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(nin, hidden)
            self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
            self.head = nn.Linear(hidden, 3)
            self.skip = nn.Linear(nin, 3)

        def forward(self, x, h=None):
            z = torch.relu(self.inp(x))
            o, h = self.gru(z, h)
            return self.head(o) + self.skip(x), h

    return Net()


def onehot(insts):
    oh = np.zeros((len(insts), len(TARGET_INSTRUMENTS)), np.float32)
    for k, i in enumerate(insts):
        oh[k, TARGET_INSTRUMENTS.index(i)] = 1
    return oh


def predict_streams(net, X, insts, dev, chunk=4000):
    """X: (S, T, F) float16 → прогноз (S, T, 3) float32; состояние с начала дня до конца."""
    import torch
    S = X.shape[0]
    oh = torch.from_numpy(onehot(insts)).to(dev)[:, None, :]
    out = np.empty((S, X.shape[1], 3), np.float32)
    net.eval()
    with torch.no_grad():
        h = None
        for s0 in range(0, X.shape[1], chunk):
            xb = torch.from_numpy(np.ascontiguousarray(X[:, s0:s0 + chunk])).to(dev).float()
            xb = torch.cat([xb, oh.expand(-1, xb.shape[1], -1)], 2)
            p, h = net(xb, h)
            out[:, s0:s0 + chunk] = p.float().cpu().numpy()
    return out


def score_streams(P, Y, insts, rows=None):
    """Средняя по клеткам дневная корреляция; rows — какие точки дня брать (None — все)."""
    cell = {}
    for k, inst in enumerate(insts):
        for j, h in enumerate(HORIZONS):
            p, y = (P[k, :, j], Y[k, :, j]) if rows is None else (P[k, rows, j], Y[k, rows, j])
            cell.setdefault((inst, h), []).append(day_corr(p, y))
    return float(np.mean([np.mean(v) for v in cell.values()])), {c: float(np.mean(v)) for c, v in cell.items()}


def train_net(X, Yn, insts, epochs, a, dev, es=None, log=print):
    """X (S,T,F) f16, Yn (S,T,3) f32 нормированные (NaN — нет таргета). es = (Xe, Ye, insts_e) или None."""
    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    S, TT, F = X.shape
    net = make_net(F + len(TARGET_INSTRUMENTS), a.hidden, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    oh = torch.from_numpy(onehot(insts)).to(dev)[:, None, :]
    best = (-np.inf, None, 0)
    bad = 0
    hist = []
    for ep in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        h = None
        z = torch.zeros(S, 3, dtype=torch.float64, device=dev)
        n_, sp, sy, spp, syy, spy = z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
        tot, cnt = 0.0, 0
        for s0 in range(0, TT, a.chunk):
            xb = torch.from_numpy(np.ascontiguousarray(X[:, s0:s0 + a.chunk])).to(dev).float()
            xb = torch.cat([xb, oh.expand(-1, xb.shape[1], -1)], 2)
            yb = torch.from_numpy(np.ascontiguousarray(Yn[:, s0:s0 + a.chunk])).to(dev)
            m = torch.isfinite(yb)
            y0 = torch.where(m, yb, torch.zeros_like(yb))
            mf = m.float()
            p, h = net(xb, h)
            mse = ((p - y0) ** 2 * mf).sum() / mf.sum().clamp(min=1)
            # корреляция за день до текущего момента: суммы прошлых кусков (без градиента) + текущий кусок
            pd, yd, md = p.double() * mf.double(), y0.double(), mf.double()
            cm = md.sum(1)
            N = n_ + cm
            SP, SY = sp + pd.sum(1), sy + yd.sum(1)
            SPP, SYY, SPY = spp + (pd * pd).sum(1), syy + (yd * yd).sum(1), spy + (pd * yd).sum(1)
            Nc = N.clamp(min=2)
            cov = SPY / Nc - SP * SY / Nc ** 2
            vp = (SPP / Nc - (SP / Nc) ** 2).clamp(min=1e-12)
            vy = (SYY / Nc - (SY / Nc) ** 2).clamp(min=1e-12)
            rho = cov / torch.sqrt(vp * vy)
            ok = (cm > 0) & (N > 50)
            w = torch.where(ok, N / cm.clamp(min=1), torch.zeros_like(N))
            lrho = -(rho * w).sum() / ok.sum().clamp(min=1)
            loss = 0.5 * mse + 0.5 * lrho.float()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            h = h.detach()
            n_, sp, sy, spp, syy, spy = N.detach(), SP.detach(), SY.detach(), SPP.detach(), SYY.detach(), SPY.detach()
            tot += float(mse)
            cnt += 1
        msg = f"  эпоха {ep}: MSE {tot / cnt:.4f}, {time.time() - t0:.0f} с"
        if es is not None:
            Xe, Ye, ie = es
            Pe = predict_streams(net, Xe, ie, dev)
            sc, _ = score_streams(Pe, Ye, ie)
            hist.append(sc)
            msg += f", ранняя остановка (каждый 3-й день внутр. проверки, все точки): {sc:.4f}"
            if sc > best[0]:
                best = (sc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep)
                bad = 0
            else:
                bad += 1
        log(msg)
        if es is not None and bad >= a.patience:
            log(f"  остановка: {a.patience} эпохи без улучшения")
            break
    if es is not None:
        net.load_state_dict(best[1])
        log(f"  лучшая эпоха {best[2]} ({best[0]:.4f})")
        return net, best[2], hist
    return net, epochs, hist


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["int", "val"], required=True)
    ap.add_argument("--data-dir", default=r"D:\hft\data")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--work", default=r"D:\hft\gru2_data")
    ap.add_argument("--preds-int", default=r"D:\hft\preds\internal")
    ap.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--block", default="base+v2+v3+v4")
    ap.add_argument("--drop", nargs="*", default=None)
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--es-every", type=int, default=3, help="ранняя остановка: каждый k-й день внутр. проверки")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=200, help="шагов в куске TBPTT (200 = 100 с)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="по умолчанию int19_gru2 / val19_gru2")
    ap.add_argument("--valid", nargs=2, default=list(VALID))
    ap.add_argument("--internal", nargs=2, default=list(INTERNAL_VALID))
    ap.add_argument("--max-pred-days", type=int, default=0, help="проба: прогноз только на первых N днях")
    ap.add_argument("--train-end", default=None, help="последний день трейна (по умолчанию: 30.04 для int, "
                                                      "14.07 для val)")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("ВНИМАНИЕ: нет CUDA — обучение на процессоре будет очень долгим")
    t0 = time.time()
    name = a.name or ("int19_gru2" if a.stage == "int" else "val19_gru2")
    os.makedirs(a.results, exist_ok=True)
    os.makedirs(a.models, exist_ok=True)
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    clip = load_clip(a.data_dir)
    names = cached_names(a.cache_dir, a.block)
    if names is None:
        raise SystemExit(f"в кэше нет блоков {a.block}")
    drop = set(DEFAULT_DROP if a.drop is None else a.drop)
    feats = [n for n in names if n not in drop]
    idx = np.array([names.index(f) for f in feats])
    log(f"[{name}] признаков {len(feats)}, GRU {a.layers}×{a.hidden}, кусок {a.chunk}, устройство {dev}")

    # ---------- статистики нормировки (по прореженному кэшу трейна; одни и те же для int и val)
    stp = os.path.join(a.results, "gru2_norm.npz")
    if os.path.isfile(stp):
        z = np.load(stp, allow_pickle=True)
        if list(z["feats"]) != feats:
            raise SystemExit(f"{stp}: другой набор признаков — удалите файл")
        ST = {i: {k: z[f"{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
        YS = {i: z[f"{i}|ys"] for i in TARGET_INSTRUMENTS}
    else:
        ST, YS = {}, {}
        tr_days = dates(TRAIN[0], "2026-04-30")
        pick = tr_days[::max(1, len(tr_days) // 40)]
        out = {"feats": np.array(feats)}
        for inst in TARGET_INSTRUMENTS:
            Xs, Ys = [], []
            for d in pick:
                got = load_day(a.cache_dir, a.block, inst, d, feats)
                if got is not None:
                    Xs.append(got[0].astype(np.float64))
                    Ys.append(clip_y32(got[1], inst, clip).astype(np.float64))
            X, Y = np.vstack(Xs), np.vstack(Ys)
            lo, hi = np.nanquantile(X, 0.001, 0), np.nanquantile(X, 0.999, 0)
            Xc = np.clip(X, lo, hi)
            mu, sd = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
            mu = np.nan_to_num(mu)
            lo, hi = np.nan_to_num(lo, nan=-np.inf), np.nan_to_num(hi, nan=np.inf)
            ST[inst] = {"lo": lo, "hi": hi, "mu": mu, "sd": sd}
            YS[inst] = np.nanstd(Y, 0)
            for k, v in ST[inst].items():
                out[f"{inst}|{k}"] = v
            out[f"{inst}|ys"] = YS[inst]
        np.savez(stp, **out)
        log(f"  статистики нормировки по {len(pick)} дн. кэша трейна → {stp}")

    # ---------- дни
    end = a.train_end or ("2026-04-30" if a.stage == "int" else (dt.date.fromisoformat(a.valid[0]) -
                                                                 dt.timedelta(days=1)).isoformat())
    start = (dt.date.fromisoformat(end) - dt.timedelta(days=a.train_days - 1)).isoformat()
    train_days = dates(start, end)
    hold = dates(*a.internal)
    es_days = hold[::a.es_every]
    log(f"  трейн {train_days[0]}..{train_days[-1]} ({len(train_days)} дн.)" +
        (f"; ранняя остановка — {len(es_days)} дн. внутр. проверки" if a.stage == "int" else ""))

    # ---------- место: перед этапом val удаляем дни трейна int, которые больше не нужны
    need = set(train_days) | (set(es_days) if a.stage == "int" else set())
    if os.path.isdir(a.work):
        for inst in os.listdir(a.work):
            p = os.path.join(a.work, inst)
            if not os.path.isdir(p):
                continue
            for f in os.listdir(p):
                if f.endswith(".npz") and f[:-4] not in need and f[:-4] not in es_days:
                    os.remove(os.path.join(p, f))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.work)) or ".").free / 1e9
    est = len(need) * 4 * T * len(feats) * 2 / 1e9
    log(f"  данных на полной сетке ≈ {est:.1f} ГБ, свободно {free:.1f} ГБ")
    if free < est * 1.1 + 3:
        raise SystemExit("не хватает места на диске для данных полной сетки (уменьшите --train-days)")

    # ---------- сборка данных
    jobs = [(a.data_dir, a.block, inst, d, idx, ST[inst], clip, os.path.join(a.work, inst, f"{d}.npz"))
            for d in sorted(need) for inst in TARGET_INSTRUMENTS]
    todo = [j for j in jobs if not os.path.isfile(j[-1])]
    log(f"  считаю признаки на полной сетке: {len(todo)} инструмент-дней из {len(jobs)}, процессов {a.workers}")
    tb = time.time()
    if todo:
        with Pool(a.workers) as pool:
            for k, (inst, d, st) in enumerate(pool.imap_unordered(build_job, todo), 1):
                if st != "ok":
                    log(f"    {inst} {d}: {st}")
                if k % 20 == 0 or k == len(todo):
                    el = time.time() - tb
                    print(f"    {k}/{len(todo)}  прошло {el / 60:.0f} мин, осталось ≈ {el / k * (len(todo) - k) / 60:.0f} мин",
                          flush=True)

    def load_set(days):
        items = [(i, d, os.path.join(a.work, i, f"{d}.npz")) for d in days for i in TARGET_INSTRUMENTS]
        items = [x for x in items if os.path.isfile(x[2])]
        X = np.empty((len(items), T, len(feats)), np.float16)
        Y = np.empty((len(items), T, 3), np.float32)
        for k, (i, d, p) in enumerate(items):
            z = np.load(p)
            X[k], Y[k] = z["X"], z["Y"]
        return X, Y, [i for i, _, _ in items], [d for _, d, _ in items]

    X, Y, insts, tdays = load_set(train_days)
    # таргеты последнего дня трейна, которые заканчиваются в следующем периоде, — не учим
    rows_ms = np.arange(T) * 500 + DELAY_MS + MAX_H_MS
    for k, d in enumerate(tdays):
        if d == train_days[-1]:
            Y[k, rows_ms >= 86_400_000] = np.nan
    Yn = Y / np.stack([YS[i] for i in insts])[:, None, :]
    log(f"  трейн в памяти: {X.shape[0]} потоков × {T} × {X.shape[2]} ({X.nbytes / 1e9:.1f} ГБ), "
        f"{(time.time() - t0) / 60:.0f} мин")

    meta_p = os.path.join(a.results, "gru2_int_meta.json")
    if a.stage == "int":
        Xe, Ye, ie, _ = load_set(es_days)
        net, best_ep, hist = train_net(X, Yn, insts, a.epochs, a, dev, es=(Xe, Ye, ie), log=log)
        with open(meta_p, "w") as f:
            json.dump({"best_epoch": best_ep, "hist": hist, "args": vars(a), "feats": feats}, f, indent=1)
        del Xe, Ye
    else:
        if not os.path.isfile(meta_p):
            raise SystemExit(f"нет {meta_p} — сначала --stage int")
        with open(meta_p) as f:
            best_ep = json.load(f)["best_epoch"]
        log(f"  эпох: {best_ep} (выбрано на внутренней проверке)")
        net, _, _ = train_net(X, Yn, insts, best_ep, a, dev, es=None, log=log)
    torch.save(net.state_dict(), os.path.join(a.models, f"{name}.pt"))

    # ---------- масштаб прогноза: std на последних днях трейна
    tail = sorted(set(tdays))[-max(2, len(set(tdays)) // 10):]
    sel = [k for k, d in enumerate(tdays) if d in tail]
    Pt = predict_streams(net, X[sel], [insts[k] for k in sel], dev)
    pstd = {}
    for inst in TARGET_INSTRUMENTS:
        ks = [n for n, k in enumerate(sel) if insts[k] == inst]
        if ks:
            pstd[inst] = {h: float(np.std(Pt[ks, :, j])) for j, h in enumerate(HORIZONS)}
    with open(os.path.join(a.results, f"{name}_predstd.json"), "w") as f:
        json.dump({**pstd, "_kind": "gru2", "_feat": f"gru2_{len(feats)}"}, f, indent=1)
    del X, Y, Yn, Pt

    # ---------- прогноз
    from experiment import save_day_preds
    rows_rep = []
    if a.stage == "int":
        pdir, days_p, rows_keep = a.preds_int, hold, np.arange(0, T, 5)
    else:
        pdir, days_p, rows_keep = a.preds_val, dates(*a.valid), None
    if a.max_pred_days:
        days_p = days_p[:a.max_pred_days]
    todo = [(i, d) for d in days_p for i in TARGET_INSTRUMENTS]
    log(f"  прогноз на {len(todo)} инструмент-днях ({'внутр. проверка, каждая 5-я точка' if a.stage == 'int' else 'валидация'})")

    def handle(batch):
        Xb = np.stack([b[2] for b in batch])
        Pb = predict_streams(net, Xb, [b[0] for b in batch], dev)
        for k, (inst, d, _, Yd) in enumerate(batch):
            P, Yk = (Pb[k], Yd) if rows_keep is None else (Pb[k][rows_keep], Yd[rows_keep])
            save_day_preds(pdir, name, inst, d, P, Yk)
            for j, h in enumerate(HORIZONS):
                rows_rep.append({"day": d, "instrument": inst, "horizon": h, "corr": day_corr(P[:, j], Yk[:, j])})

    batch = []
    if a.stage == "val":
        for inst, d in todo:
            got = load_day(a.cache_dir, a.block, inst, d, feats)
            if got is None:
                continue
            Xd, Y32, rws = got
            if len(rws) != T:
                raise SystemExit(f"{inst} {d}: день валидации в кэше прорежен")
            batch.append((inst, d, normalize(Xd, ST[inst]), clip_y32(Y32, inst, clip)))
            if len(batch) == 16:
                handle(batch)
                batch = []
    else:
        stored = [(i, d) for i, d in todo if os.path.isfile(os.path.join(a.work, i, f"{d}.npz"))]
        rest = [(i, d) for i, d in todo if (i, d) not in set(stored)]
        for i, d in stored:
            z = np.load(os.path.join(a.work, i, f"{d}.npz"))
            batch.append((i, d, z["X"], z["Y"]))
            if len(batch) == 16:
                handle(batch)
                batch = []
        jobs = [(a.data_dir, a.block, i, d, idx, ST[i], clip) for i, d in rest]
        with Pool(a.workers) as pool:
            for k, (i, d, Xd, Yd) in enumerate(pool.imap(feat_job, jobs), 1):
                if Xd is not None:
                    batch.append((i, d, Xd, Yd))
                if len(batch) == 16:
                    handle(batch)
                    batch = []
                if k % 40 == 0:
                    print(f"    прогноз: {k}/{len(jobs)}, {(time.time() - t0) / 60:.0f} мин", flush=True)
    if batch:
        handle(batch)

    # ---------- отчёт
    cells = {}
    for r in rows_rep:
        cells.setdefault((r["instrument"], r["horizon"]), []).append(r["corr"])
    log("\ninstrument           horizon      corr")
    for i in TARGET_INSTRUMENTS:
        for h in HORIZONS:
            if (i, h) in cells:
                log(f"{i:20} {h:8} {np.mean(cells[(i, h)]):9.4f}")
    sc = float(np.mean([np.mean(v) for v in cells.values()])) if len(cells) == 12 else float("nan")
    what = ("внутренней проверки (каждая 5-я точка — не настоящая валидация)" if a.stage == "int" else "")
    log(f"\nSCORE {what}: {sc:.4f}   (модель {name}, {(time.time() - t0) / 60:.0f} мин)")
    with open(os.path.join(a.results, f"{name}_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
