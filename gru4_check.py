"""Проверка numpy-версии GRU v4 на настоящих данных (до финального обучения).
29.11: для сетей агента (файл сети) и gru4v7 (два блока признаков) проверяется torch-версия для predict.py
(gru4t.py, CPU) — те же шаги, сравнение с прогнозом, который gru4.py сохранил на валидации.

1. Берёт сети val21_<tag> (models\\val21_<tag>_s*.pt — их обучил gru4.py --stage val на GPU) и переводит их
   в формат predict.py: models\\val21_<tag>\\model.json + gru4.npz.
2. На нескольких днях валидации считает прогноз ТАК ЖЕ, как predict.py при сдаче: признаки из сырых данных,
   numpy-сеть, — и сравнивает с прогнозом torch, который gru4.py сохранил в D:\\hft\\preds\\valid\\val21_<tag>.
   Ждём: корреляция с прогнозом torch ≈ 1, корреляция с таргетом та же, что у torch.
3. Время numpy-сети на один день (4 инструмента).

  py -3.13 gru4_check.py --tag gru4e5
  py -3.13 gru4_check.py --tag gru4o6 --days 2026-07-20 2026-08-21 2026-09-10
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
    ap.add_argument("--tag", default="gru4e5")
    ap.add_argument("--days", nargs="+", default=["2026-07-20", "2026-08-21", "2026-09-10"])
    a = ap.parse_args()

    import torch
    from cache import cached_names
    from gru4 import export_model, export_model_torch

    name = f"val21_{a.tag}"
    with open(os.path.join(a.results, f"{a.tag}_int_meta.json")) as f:
        mj = json.load(f)
    args = mj["args"]
    with open(os.path.join(a.models, f"{name}_arch.json")) as f:
        aj = json.load(f)
    feats2 = list(aj.get("feats2") or [])
    use_torch = bool(aj.get("net_file") or aj.get("block2"))
    feats = aj["feats"][:len(aj["feats"]) - len(feats2)]
    z = np.load(os.path.join(a.results, f"{args.get('norm_tag', 'gru3')}_norm.npz"), allow_pickle=True)
    if list(z["feats"]) != feats:
        raise SystemExit("нормировка и сеть — разные наборы признаков")
    ST = {i: {k: z[f"{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
    ST2 = None
    if feats2:
        z2 = np.load(os.path.join(a.results, f"{args['norm_tag2']}_norm.npz"), allow_pickle=True)
        if list(z2["feats"]) != feats2:
            raise SystemExit("нормировка второго блока и сеть — разные наборы признаков")
        ST2 = {i: {k: z2[f"{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
    sds = []
    for sd in aj["seeds"]:
        p = os.path.join(a.models, f"{name}_s{sd}.pt")
        if not os.path.isfile(p):
            raise SystemExit(f"нет {p}")
        sds.append(torch.load(p, map_location="cpu"))
    arch = {k: aj[k] for k in ("hidden", "layers", "cross", "cross_pos", "heads", "ple_bins")}
    with open(os.path.join(a.results, f"{name}_predstd.json")) as f:
        pstd = {k: v for k, v in json.load(f).items() if not k.startswith("_")}

    class _N:                                       # export_model берёт state_dict() у сетей
        def __init__(self, sd):
            self.sd = sd

        def state_dict(self):
            return self.sd

    if use_torch:
        edges = None
        if arch["ple_bins"] > 0:
            if "lo" not in sds[0] or "wd" not in sds[0]:
                raise SystemExit("у сети нет буферов lo/wd (корзины кодирования) — не могу восстановить границы")
            lo, wd = sds[0]["lo"].numpy(), sds[0]["wd"].numpy()
            edges = np.concatenate([lo, lo[:, -1:] + wd[:, -1:]], 1).astype(np.float32)   # форма; значения — из весов
        mpath = export_model_torch([_N(s) for s in sds], ST, ST2, feats, feats2, edges, os.path.join(a.models, name),
                                   name, a.tag, pstd, None, arch, aj.get("net_file") or "", aj.get("net_sha") or "")
        kind = "torch (CPU)"
    else:
        mpath = export_model([_N(s) for s in sds], ST, feats, os.path.join(a.models, name), name, a.tag, pstd, None, arch)
        kind = "numpy"
    print(f"модель для predict.py ({kind}): {mpath}  (признаков {len(feats)}+{len(feats2)}, сидов {len(sds)}, "
          f"{json.dumps(arch)})")

    import predict as pr
    m = pr.load_model(mpath)
    block = args["block"].split("+")
    comp = {"v2": (pr.compute_v2, pr.V2_NAMES), "v3": (pr.compute_v3, pr.V3_NAMES), "v4": (pr.compute_v4, pr.V4_NAMES),
            "v5": (pr.compute_v5, pr.V5_NAMES), "v6": (pr.compute_v6, pr.V6_NAMES), "v7": (pr.compute_v7, pr.V7_NAMES)}
    names = list(cached_names(a.cache_dir, args["block"]))
    allnames = list(pr.FEATURE_NAMES) + [n for b in block[1:] for n in comp[b][1]]
    if allnames != names:
        raise SystemExit("порядок признаков в кэше и в predict.py разный")
    b2 = aj.get("block2") or ""
    if b2:
        if b2 not in comp:
            raise SystemExit(f"второй блок {b2}: predict.py его не считает")
        allnames = allnames + list(comp[b2][1])
    ok_all = True
    for d in a.days:
        t0 = time.time()
        cache = {}
        Xs = {}
        for inst in TARGET_INSTRUMENTS:
            Xall = pr.compute_features(a.data_dir, inst, d, cache)
            for b in block[1:] + ([b2] if b2 else []):
                Xall = np.hstack([Xall, comp[b][0](a.data_dir, inst, d, cache)])
            Xs[inst] = Xall
        tf = time.time() - t0
        t1 = time.time()
        pr.gru3_precompute(m, Xs, allnames)
        tn = time.time() - t1
        print(f"\n{d}: признаки {tf:.0f} с, сеть ({kind}) {tn:.0f} с (4 инструмента)")
        print(f"  {'инструмент':18} {'гор.':6} {'corr(numpy, torch)':>19} {'max|Δ|/std':>11} "
              f"{'corr с y: torch':>16} {'numpy':>7}")
        for inst in TARGET_INSTRUMENTS:
            pt = os.path.join(a.preds_val, name, inst, f"{d}.npy")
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
    print("\nИТОГ: " + (f"{kind}-версия для predict.py совпадает с обучением — можно запускать финал" if ok_all else
                       "ЕСТЬ РАСХОЖДЕНИЯ — пришлите лог, финал не запускать"))
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
