"""Проверка numpy-версии GRU v3 на настоящих данных (до финального обучения).

1. Берёт сети val20_gru3 (models\\val20_gru3_s0.pt, _s1.pt — их обучил gru3.py --stage val на GPU) и
   переводит их в формат predict.py: models\\val20_gru3\\model.json + gru3.npz.
2. На нескольких днях валидации считает прогноз ТАК ЖЕ, как predict.py при сдаче: признаки из сырых данных,
   numpy-сеть, — и сравнивает с прогнозом torch, который gru3.py сохранил в D:\\hft\\preds\\valid\\val20_gru3.
   Ждём: корреляция с прогнозом torch ≈ 1, корреляция с таргетом та же, что у torch.
3. Время numpy-сети на один день (4 инструмента).

  py -3.13 gru3_check.py --days 2026-07-20 2026-08-21 2026-09-10
"""
import argparse
import json
import os
import time

import numpy as np

from common import HORIZONS, TARGET_INSTRUMENTS
from metric import day_corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"D:\hft\data")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    ap.add_argument("--name", default="val20_gru3")
    ap.add_argument("--days", nargs="+", default=["2026-07-20", "2026-08-21", "2026-09-10"])
    a = ap.parse_args()

    import torch
    from cache import cached_names
    from gru2 import DEFAULT_DROP, make_net
    from gru3 import export_model

    with open(os.path.join(a.results, "gru3_int_meta.json")) as f:
        mj = json.load(f)
    args = mj["args"]
    feats = mj["feats"]
    z = np.load(os.path.join(a.results, "gru3_norm.npz"), allow_pickle=True)
    if list(z["feats"]) != feats:
        raise SystemExit("gru3_norm.npz и gru3_int_meta.json — разные наборы признаков")
    ST = {i: {k: z[f"{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
    nets = []
    for sd in mj["seeds"]:
        p = os.path.join(a.models, f"{a.name}_s{sd}.pt")
        if not os.path.isfile(p):
            raise SystemExit(f"нет {p}")
        net = make_net(len(feats) + len(TARGET_INSTRUMENTS), args["hidden"], args["layers"])
        net.load_state_dict(torch.load(p, map_location="cpu"))
        nets.append(net)
    with open(os.path.join(a.results, f"{a.name}_predstd.json")) as f:
        pstd = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    mpath = export_model(nets, ST, feats, os.path.join(a.models, a.name), a.name, args["tag"], pstd, None)
    print(f"модель для predict.py: {mpath}  (признаков {len(feats)}, сидов {len(nets)})")

    import predict as pr
    m = pr.load_model(mpath)
    names = [n for n in cached_names(a.cache_dir, args["block"])]
    ok_all = True
    for d in a.days:
        t0 = time.time()
        cache = {}
        Xs = {}
        for inst in TARGET_INSTRUMENTS:
            Xall = pr.compute_features(a.data_dir, inst, d, cache)
            for fn in (pr.compute_v2, pr.compute_v3, pr.compute_v4, pr.compute_v5):
                Xall = np.hstack([Xall, fn(a.data_dir, inst, d, cache)])
            Xs[inst] = Xall
        allnames = pr.FEATURE_NAMES + pr.V2_NAMES + pr.V3_NAMES + pr.V4_NAMES + pr.V5_NAMES
        if allnames != names:
            raise SystemExit("порядок признаков в кэше и в predict.py разный")
        tf = time.time() - t0
        t1 = time.time()
        pr.gru3_precompute(m, Xs, allnames)
        tn = time.time() - t1
        print(f"\n{d}: признаки {tf:.0f} с, numpy-сеть {tn:.0f} с (4 инструмента)")
        print(f"  {'инструмент':18} {'гор.':6} {'corr(numpy, torch)':>19} {'max|Δ|/std':>11} "
              f"{'corr с y: torch':>16} {'numpy':>7}")
        for inst in TARGET_INSTRUMENTS:
            pt = os.path.join(a.preds_val, a.name, inst, f"{d}.npy")
            py = os.path.join(a.preds_val, "_y", inst, f"{d}.npy")
            if not os.path.isfile(pt):
                print(f"  {inst}: нет {pt}")
                ok_all = False
                continue
            Pt = np.load(pt).astype(np.float64)
            Y = np.load(py).astype(np.float64)
            Pn = m["_pre"][inst]
            for j, h in enumerate(HORIZONS):
                c = np.corrcoef(Pn[:, j], Pt[:, j])[0, 1]
                dm = np.max(np.abs(Pn[:, j] - Pt[:, j])) / (np.std(Pt[:, j]) + 1e-12)
                ok = np.isfinite(Y[:, j])
                ct, cn = day_corr(Pt[ok, j], Y[ok, j]), day_corr(Pn[ok, j], Y[ok, j])
                flag = "" if c > 0.999 else "   <-- РАСХОЖДЕНИЕ"
                ok_all &= c > 0.999
                print(f"  {inst:18} {h:6} {c:19.6f} {dm:11.4f} {ct:16.4f} {cn:7.4f}{flag}")
    print("\nИТОГ: " + ("numpy совпадает с torch — можно запускать финал" if ok_all else
                       "ЕСТЬ РАСХОЖДЕНИЯ — пришлите лог, финал не запускать"))
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
