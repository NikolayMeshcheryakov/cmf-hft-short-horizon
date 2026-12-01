"""GRU v3 — продолжение gru2.py (та же сеть и тот же лосс), исправлено то, что у gru2 не сработало:
  • на входе признаки base+v2+v3+v4+v5 (v5 — дисбаланс соседних перпов, гонка очередей и т.д.);
  • больше данных: 150 дней трейна вместо 60 (данные на полной сетке хранятся на диске в .npy и читаются
    кусками через memmap, в памяти не держатся);
  • шаг обучения 3e-4 с косинусным спадом до 5% (у gru2 при 1e-3 качество падало уже с 3-й эпохи);
  • 2 сида, прогноз — среднее сетей;
  • батч делится на группы потоков (--max-batch), чтобы не упираться в память видеокарты.

Сеть: вход + one-hot инструмента → Linear 256 (ReLU) → GRU 256 ×2 → 3 горизонта, плюс обход Linear → 3;
состояние с начала дня до конца. Лосс: ½·MSE + ½·(−Пирсон за день до текущего момента · n/m).

Протокол как у gru2: --stage int (150 дней до 30.04, ранняя остановка на каждом 3-м дне внутренней проверки,
прогноз на всех её днях → preds\\internal\\int20_gru3) и --stage val (150 дней до 14.07, эпох — как
выбрано на int, прогноз на валидации → preds\\valid\\val20_gru3).

  py -3.13 gru3.py --stage int
  py -3.13 gru3.py --stage val
  py -3.13 gru3.py --stage final      # сдача: 150 дней по 14.09 (трейн + валидация), эпох как на int,
                                      # без прогноза; → models\fin20_gru3 (model.json + gru3.npz для numpy)
"""
import argparse
import datetime as dt
import json
import math
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

from cache import TRAIN, VALID, cached_names, load_day
from common import HORIZONS, TARGET_INSTRUMENTS, dates, load_clip
from gru2 import (DEFAULT_DROP, DELAY_MS, INTERNAL_VALID, MAX_H_MS, T, clip_y32, full_features, make_net,
                  normalize, onehot, score_streams, targets32)
from metric import day_corr


# ================================================================ данные на диске
def paths(work, inst, d):
    b = os.path.join(work, inst, d)
    return b + "_X.npy", b + "_Y.npy"


def build_job(job):
    data_dir, block, inst, d, idx, st, clip, work = job
    px, py = paths(work, inst, d)
    if os.path.isfile(px) and os.path.isfile(py):
        return inst, d, "есть"
    Y = targets32(data_dir, inst, d, clip)
    if Y is None:
        return inst, d, "нет таргетов"
    try:
        X = normalize(full_features(data_dir, block, inst, d, idx), st)
    except Exception as e:
        return inst, d, f"ошибка: {e}"
    os.makedirs(os.path.dirname(px), exist_ok=True)
    for p, arr in ((py, Y), (px, X)):
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, p)
    return inst, d, "ok"


def feat_job(job):
    data_dir, block, inst, d, idx, st, clip = job
    Y = targets32(data_dir, inst, d, clip)
    if Y is None:
        return inst, d, None, None
    try:
        X = normalize(full_features(data_dir, block, inst, d, idx), st)
    except Exception:
        return inst, d, None, None
    return inst, d, X, Y


BUF = 2000          # строк за одно чтение с диска (кратно --chunk)


def gather(X, s0, L):
    """X — список массивов (T, F) (memmap или в памяти) → (S, L', F) float16."""
    return np.stack([x[s0:s0 + L] for x in X])


# ================================================================ сеть
def predict_streams(nets, X, insts, dev, chunk=4000):
    """Среднее прогнозов нескольких сетей; X — список (T, F). → (S, T, 3) float32."""
    import torch
    S = len(X)
    oh = torch.from_numpy(onehot(insts)).to(dev)[:, None, :]
    out = np.zeros((S, T, 3), np.float32)
    for net in nets:
        net.eval()
        with torch.no_grad():
            h = None
            for s0 in range(0, T, chunk):
                xb = torch.from_numpy(gather(X, s0, chunk)).to(dev).float()
                xb = torch.cat([xb, oh.expand(-1, xb.shape[1], -1)], 2)
                p, h = net(xb, h)
                out[:, s0:s0 + chunk] += p.float().cpu().numpy() / len(nets)
    return out


def train_net(X, Yn, insts, a, dev, seed, stop_at=None, es=None, log=print):
    """X — список (T,F) memmap, Yn (S,T,3) нормированные. Косинусный спад шага за a.epochs эпох;
    stop_at — остановиться после этой эпохи (этап val). es = (Xe, Ye, ie) — ранняя остановка."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X)
    F = X[0].shape[1]
    net = make_net(F + len(TARGET_INSTRUMENTS), a.hidden, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps_ep = math.ceil(T / a.chunk)
    total = steps_ep * a.epochs
    groups = [list(range(g, min(g + a.max_batch, S))) for g in range(0, S, a.max_batch)]
    ohs = [torch.from_numpy(onehot([insts[k] for k in g])).to(dev)[:, None, :] for g in groups]
    best = (-np.inf, None, 0)
    bad, hist, step = 0, [], 0
    last = stop_at or a.epochs
    for ep in range(1, last + 1):
        net.train()
        t0 = time.time()
        hs = [None] * len(groups)
        z = torch.zeros(S, 3, dtype=torch.float64, device=dev)
        st = [z.clone() for _ in range(6)]           # n, Σp, Σy, Σp², Σy², Σpy по потокам
        tot, cnt = 0.0, 0
        buf, b0 = None, -1
        bufl = a.chunk * max(1, BUF // a.chunk)
        for s0 in range(0, T, a.chunk):
            if buf is None or s0 >= b0 + bufl:           # читаем с диска крупными кусками (меньше обращений)
                b0 = s0
                buf = gather(X, b0, bufl)
            lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(step, total) / total)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            step += 1
            for gi, g in enumerate(groups):
                xb = torch.from_numpy(np.ascontiguousarray(buf[g[0]:g[-1] + 1, s0 - b0:s0 - b0 + a.chunk])).to(dev).float()
                xb = torch.cat([xb, ohs[gi].expand(-1, xb.shape[1], -1)], 2)
                yb = torch.from_numpy(np.ascontiguousarray(Yn[g[0]:g[-1] + 1, s0:s0 + a.chunk])).to(dev)
                m = torch.isfinite(yb)
                y0 = torch.where(m, yb, torch.zeros_like(yb))
                mf = m.float()
                p, h = net(xb, hs[gi])
                mse = ((p - y0) ** 2 * mf).sum() / mf.sum().clamp(min=1)
                pd, yd, md = p.double() * mf.double(), y0.double(), mf.double()
                sl = slice(g[0], g[-1] + 1)
                cm = md.sum(1)
                N = st[0][sl] + cm
                SP, SY = st[1][sl] + pd.sum(1), st[2][sl] + yd.sum(1)
                SPP, SYY, SPY = st[3][sl] + (pd * pd).sum(1), st[4][sl] + (yd * yd).sum(1), st[5][sl] + (pd * yd).sum(1)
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
                hs[gi] = h.detach()
                for j, v in enumerate((N, SP, SY, SPP, SYY, SPY)):
                    st[j][sl] = v.detach()
                tot += float(mse.detach())
                cnt += 1
        msg = f"  сид {seed}, эпоха {ep}: MSE {tot / cnt:.4f}, шаг {lr:.1e}, {time.time() - t0:.0f} с"
        if es is not None:
            Xe, Ye, ie = es
            sc, _ = score_streams(predict_streams([net], Xe, ie, dev), Ye, ie)
            hist.append(sc)
            msg += f", ранняя остановка: {sc:.4f}"
            if sc > best[0]:
                best = (sc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep)
                bad = 0
            else:
                bad += 1
        log(msg)
        if es is not None and bad >= a.patience:
            log(f"  сид {seed}: {a.patience} эпохи без улучшения — стоп")
            break
    if es is not None:
        net.load_state_dict(best[1])
        log(f"  сид {seed}: лучшая эпоха {best[2]} ({best[0]:.4f})")
        return net, best[2], hist
    return net, last, hist


# ================================================================ модель для predict.py
def export_model(nets, ST, feats, out_dir, name, tag, pstd, train):
    """Сети torch → models/<имя>/gru3.npz (веса, нормировка) + model.json, как у остальных моделей."""
    from experiment import save_model_meta
    from gru3np import GRU3Numpy
    os.makedirs(out_dir, exist_ok=True)
    g = GRU3Numpy.from_state_dicts([n.state_dict() for n in nets], ST, feats)
    g.save(os.path.join(out_dir, "gru3.npz"))
    meta = save_model_meta(feats)
    meta.update({"type": "gru3", "name": name, "train": train, "precision": "float64", "file": "gru3.npz",
                 "inst_index": {i: k for k, i in enumerate(TARGET_INSTRUMENTS)}, "pred_std": pstd,
                 "feat_id": f"{tag}_{len(feats)}", "layers": g.layers, "hidden": g.hidden, "seeds": len(nets)})
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return os.path.join(out_dir, "model.json")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["int", "val", "final"], required=True)
    ap.add_argument("--data-dir", default=r"D:\hft\data")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--work", default=r"D:\hft\gru3_data")
    ap.add_argument("--preds-int", default=r"D:\hft\preds\internal")
    ap.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--block", default="base+v2+v3+v4+v5")
    ap.add_argument("--drop", nargs="*", default=None)
    ap.add_argument("--train-days", type=int, default=150)
    ap.add_argument("--es-every", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10, help="длина косинусного спада и максимум эпох")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--max-batch", type=int, default=320, help="потоков в одной группе (память видеокарты)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-pred-days", type=int, default=0)
    ap.add_argument("--tag", default="gru3")
    ap.add_argument("--name", default=None, help="по умолчанию int20_gru3 / val20_gru3")
    ap.add_argument("--valid", nargs=2, default=list(VALID))
    ap.add_argument("--internal", nargs=2, default=list(INTERNAL_VALID))
    ap.add_argument("--train-end", default=None)
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    name = a.name or {"int": f"int20_{a.tag}", "val": f"val20_{a.tag}", "final": f"fin20_{a.tag}"}[a.stage]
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
    log(f"[{name}] признаков {len(feats)} ({a.block}), GRU {a.layers}×{a.hidden}, кусок {a.chunk}, "
        f"шаг {a.lr} (косинус, {a.epochs} эп.), сиды {a.seeds}, устройство {dev}")

    # ---------- нормировка (по прореженному кэшу трейна)
    stp = os.path.join(a.results, f"{a.tag}_norm.npz")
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
            ST[inst] = {"lo": np.nan_to_num(lo, nan=-np.inf), "hi": np.nan_to_num(hi, nan=np.inf),
                        "mu": np.nan_to_num(mu), "sd": sd}
            YS[inst] = np.nanstd(Y, 0)
            for k, v in ST[inst].items():
                out[f"{inst}|{k}"] = v
            out[f"{inst}|ys"] = YS[inst]
        np.savez(stp, **out)
        log(f"  статистики нормировки по {len(pick)} дн. кэша трейна → {stp}")

    # ---------- дни
    end = a.train_end or ("2026-04-30" if a.stage == "int" else a.valid[1] if a.stage == "final" else
                          (dt.date.fromisoformat(a.valid[0]) - dt.timedelta(days=1)).isoformat())
    start = (dt.date.fromisoformat(end) - dt.timedelta(days=a.train_days - 1)).isoformat()
    train_days = dates(start, end)
    hold = dates(*a.internal)
    es_days = hold[::a.es_every]
    need = set(train_days) | (set(es_days) if a.stage == "int" else set())
    log(f"  трейн {train_days[0]}..{train_days[-1]} ({len(train_days)} дн.)" +
        (f"; ранняя остановка — {len(es_days)} дн. внутр. проверки" if a.stage == "int" else ""))

    # ---------- место: удаляем дни, которые больше не нужны
    if os.path.isdir(a.work):
        for inst in os.listdir(a.work):
            p = os.path.join(a.work, inst)
            if os.path.isdir(p):
                for f in os.listdir(p):
                    if f.endswith(".npy") and f.split("_")[0] not in need:
                        os.remove(os.path.join(p, f))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.work)) or ".").free / 1e9
    have = sum(os.path.isfile(paths(a.work, i, d)[0]) for d in need for i in TARGET_INSTRUMENTS)
    est = (len(need) * 4 - have) * T * len(feats) * 2 / 1e9
    log(f"  дописать на диск ≈ {est:.1f} ГБ, свободно {free:.1f} ГБ")
    if free < est * 1.05 + 3:
        raise SystemExit("не хватает места на диске (уменьшите --train-days)")

    jobs = [(a.data_dir, a.block, inst, d, idx, ST[inst], clip, a.work) for d in sorted(need) for inst in TARGET_INSTRUMENTS]
    todo = [j for j in jobs if not os.path.isfile(paths(a.work, j[2], j[3])[0])]
    log(f"  признаки на полной сетке: {len(todo)} инструмент-дней из {len(jobs)}, процессов {a.workers}")
    tb = time.time()
    if todo:
        with Pool(a.workers) as pool:
            for k, (inst, d, stt) in enumerate(pool.imap_unordered(build_job, todo), 1):
                if stt not in ("ok", "есть"):
                    log(f"    {inst} {d}: {stt}")
                if k % 40 == 0 or k == len(todo):
                    el = time.time() - tb
                    print(f"    {k}/{len(todo)}  прошло {el / 60:.0f} мин, осталось ≈ {el / k * (len(todo) - k) / 60:.0f} мин",
                          flush=True)

    def open_set(days):
        items = [(i, d) for d in days for i in TARGET_INSTRUMENTS if os.path.isfile(paths(a.work, i, d)[0])]
        X = [np.load(paths(a.work, i, d)[0], mmap_mode="r") for i, d in items]
        Y = np.stack([np.load(paths(a.work, i, d)[1]) for i, d in items]) if items else None
        return X, Y, [i for i, _ in items], [d for _, d in items]

    X, Y, insts, tdays = open_set(train_days)
    rows_ms = np.arange(T) * 500 + DELAY_MS + MAX_H_MS
    for k, d in enumerate(tdays):
        if d == train_days[-1]:
            Y[k, rows_ms >= 86_400_000] = np.nan
    Yn = (Y / np.stack([YS[i] for i in insts])[:, None, :]).astype(np.float32)
    del Y
    log(f"  трейн: {len(X)} потоков (данные с диска), {(time.time() - t0) / 60:.0f} мин")

    meta_p = os.path.join(a.results, f"{a.tag}_int_meta.json")
    nets = []
    if a.stage == "int":
        Xe, Ye, ie, _ = open_set(es_days)
        eps, hists = [], []
        for sd in a.seeds:
            net, be, hist = train_net(X, Yn, insts, a, dev, sd, es=(Xe, Ye, ie), log=log)
            nets.append(net)
            eps.append(be)
            hists.append(hist)
        sc, _ = score_streams(predict_streams(nets, Xe, ie, dev), Ye, ie)
        log(f"  среднее {len(nets)} сетей на днях ранней остановки: {sc:.4f}")
        with open(meta_p, "w") as f:
            json.dump({"best_epochs": eps, "seeds": a.seeds, "hist": hists, "args": vars(a), "feats": feats}, f, indent=1)
    else:
        if not os.path.isfile(meta_p):
            raise SystemExit(f"нет {meta_p} — сначала --stage int")
        with open(meta_p) as f:
            mj = json.load(f)
        for sd, be in zip(mj["seeds"], mj["best_epochs"]):
            log(f"  сид {sd}: эпох {be} (выбрано на внутренней проверке)")
            net, _, _ = train_net(X, Yn, insts, a, dev, sd, stop_at=be, log=log)
            nets.append(net)
    for sd, net in zip(a.seeds, nets):
        torch.save(net.state_dict(), os.path.join(a.models, f"{name}_s{sd}.pt"))

    # ---------- масштаб прогноза: std на последних днях трейна
    tail = sorted(set(tdays))[-max(2, len(set(tdays)) // 10):]
    sel = [k for k, d in enumerate(tdays) if d in tail]
    Pt = predict_streams(nets, [X[k] for k in sel], [insts[k] for k in sel], dev)
    pstd = {}
    for inst in TARGET_INSTRUMENTS:
        ks = [n for n, k in enumerate(sel) if insts[k] == inst]
        if ks:
            pstd[inst] = {h: float(np.std(Pt[ks, :, j])) for j, h in enumerate(HORIZONS)}
    with open(os.path.join(a.results, f"{name}_predstd.json"), "w") as f:
        json.dump({**pstd, "_kind": a.tag, "_feat": f"{a.tag}_{len(feats)}"}, f, indent=1)
    del Yn, Pt
    mj = export_model(nets, ST, feats, os.path.join(a.models, name), name, a.tag, pstd,
                      [train_days[0], train_days[-1]])
    log(f"  модель для predict.py (numpy): {mj}")
    if a.stage == "final":
        log(f"\nГОТОВО: {name}, трейн {train_days[0]}..{train_days[-1]}, {(time.time() - t0) / 60:.0f} мин")
        with open(os.path.join(a.results, f"{name}_report.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")
        return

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
    log(f"  прогноз на {len(todo)} инструмент-днях")

    def handle(batch):
        Pb = predict_streams(nets, [b[2] for b in batch], [b[0] for b in batch], dev)
        for k, (inst, d, _, Yd) in enumerate(batch):
            P, Yk = (Pb[k], Yd) if rows_keep is None else (Pb[k][rows_keep], Yd[rows_keep])
            save_day_preds(pdir, name, inst, d, P, Yk)
            for j, h in enumerate(HORIZONS):
                rows_rep.append((inst, h, day_corr(P[:, j], Yk[:, j])))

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
        stored = [(i, d) for i, d in todo if os.path.isfile(paths(a.work, i, d)[0])]
        sset = set(stored)
        rest = [(i, d) for i, d in todo if (i, d) not in sset]
        for i, d in stored:
            px, py = paths(a.work, i, d)
            batch.append((i, d, np.load(px), np.load(py)))
            if len(batch) == 16:
                handle(batch)
                batch = []
        jobs = [(a.data_dir, a.block, i, d, idx, ST[i], clip) for i, d in rest]
        if jobs:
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

    cells = {}
    for inst, h, c in rows_rep:
        cells.setdefault((inst, h), []).append(c)
    log("\ninstrument           horizon      corr")
    for i in TARGET_INSTRUMENTS:
        for h in HORIZONS:
            if (i, h) in cells:
                log(f"{i:20} {h:8} {np.mean(cells[(i, h)]):9.4f}")
    sc = float(np.mean([np.mean(v) for v in cells.values()])) if len(cells) == 12 else float("nan")
    what = "внутренней проверки (каждая 5-я точка — не настоящая валидация)" if a.stage == "int" else ""
    log(f"\nSCORE {what}: {sc:.4f}   (модель {name}, {(time.time() - t0) / 60:.0f} мин)")
    with open(os.path.join(a.results, f"{name}_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
