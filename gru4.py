"""GRU v4 — gru3 + то, что дало прирост С. Мурылеву в v3 (защита 14.11):
  • СВЯЗЬ МЕЖДУ АКТИВАМИ. В gru3 каждый инструмент-день — отдельный поток, сеть видит соседей только через
    признаки. Здесь четыре инструмента одного дня идут вместе, и на каждом шаге 500 мс их состояния GRU
    смешиваются: --cross attn (внимание между 4 активами; у Мурылева +0.0059) или --cross mean (среднее
    состояний трёх соседей; +0.0050). Смешиваются состояния ОДНОГО И ТОГО ЖЕ момента t — вперёд сеть не смотрит.
    --cross-pos end — после последнего слоя GRU (как у Мурылева), mid — между слоями, both — и там и там.
    Слой смешивания стартует с нулевым вкладом: в начале обучения сеть совпадает с gru3.
  • КУСОЧНО-ЛИНЕЙНОЕ КОДИРОВАНИЕ признаков (--ple-bins 32; у Мурылева GRU +0.0028): признак x режется на 32
    корзины по квантилям трейна, сеть получает для каждой корзины clip((x − левая граница)/ширина, 0, 1).
    Сырые признаки тоже подаются (и идут в линейный обход). --ple-bins 0 — выключить.
Остальное как в gru3: Linear 256 → GRU 256 ×2 → 3 горизонта + обход Linear; состояние с начала дня до конца;
лосс ½·MSE + ½·(−Пирсон за день до текущего момента · n/m); косинусный спад шага; сиды усредняются.

Данные — те же файлы, что у gru3 (D:\\hft\\gru3_data, нормировка results\\gru3_norm.npz): если gru3_data на месте,
признаки заново не считаются. Файлы данных этот скрипт НЕ удаляет.

  py -3.13 gru4.py --stage int                       # → preds\\internal\\int21_gru4
  py -3.13 gru4.py --stage val                       # → preds\\valid\\val21_gru4
  py -3.13 gru4.py --stage final --tag gru4e5       # сдача: 150 дней по 14.09 (трейн + валидация); настройки сети
                                                     # и эпохи — как на этапе int этого тега; → models\\fin21_<tag>\\
                                                     # model.json + gru4.npz (numpy, для predict.py)
  py -3.13 gru4.py --stage int --no-predict --train-days 60 --seeds 0 --tag abl_attn --cross attn   # сравнение вариантов

ВТОРОЙ БЛОК ПРИЗНАКОВ (21.11, gru4v7): --block2 v7 --feats2 results\\gru4v7_feats.txt --work2 C:\\hft_gru_v7
  --norm-tag2 gru4v7. Основные признаки берутся из --work (gru3_data, как раньше), признаки второго блока —
  из --work2 (своя папка, своя нормировка), при чтении склеиваются справа: [основные | второй блок].
  Сеть та же, вход шире. Этап final (29.11) — через torch: models\\fin21_<tag>\\ с type gru4t (см. export_model_torch).

СЕТЬ ИЗ ФАЙЛА (24.11, autoresearch): --net-file nets\\x.py — файл с функцией make_net(nfeat, hidden, layers, cross,
  cross_pos, heads, edges) (тот же интерфейс, что make_net4) и, по желанию, словарём HP = {"lr": ..., "hidden": ...}
  (только ключи из HP_RULES, в их границах). Лосс, данные, метрика — прежние. Этапы int, val и final (29.11: финал
  берёт файл сети из int-меты, сверяет отпечаток и сохраняет модель для predict.py на torch, type gru4t).
  --research: короткая попытка для autoresearch_gru.py — обучить ровно --epochs эпох (без ранней остановки),
  прогноз на днях ранней остановки, корреляции по дням и клеткам → results\\<tag>_research.json; сети и прогнозы
  не сохраняются.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np

from cache import TRAIN, VALID, cached_names, load_day
from common import HORIZONS, TARGET_INSTRUMENTS, dates, load_clip
from gru2 import DEFAULT_DROP, DELAY_MS, INTERNAL_VALID, MAX_H_MS, T, clip_y32, normalize
from gru3 import BUF, build_job, feat_job, gather, paths
from metric import day_corr

NI = len(TARGET_INSTRUMENTS)          # 4 актива в одной группе-дне
MAKE_NET = None                       # сеть из --net-file (иначе make_net4)
# что файл сети может поменять через HP: тип, границы (или список допустимых значений)
HP_RULES = {"lr": (float, 1e-5, 3e-3), "hidden": (int, 32, 512), "layers": (int, 1, 4), "heads": (int, 1, 16),
            "chunk": (int, 50, 800), "ple_bins": (int, 0, 64),
            "cross": (str, ("none", "mean", "attn")), "cross_pos": (str, ("end", "mid", "both"))}


def load_net_file(path):
    """→ (make_net, HP, sha1 текста). Ошибки — по-английски: их читает языковая модель в autoresearch."""
    with open(path, "rb") as f:
        sha = hashlib.sha1(f.read()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location("agent_net_" + sha, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "make_net", None)):
        raise SystemExit(f"{path}: no function make_net")
    hp = getattr(mod, "HP", {}) or {}
    return mod.make_net, check_hp(hp), sha


def check_hp(hp):
    if not isinstance(hp, dict):
        raise SystemExit("HP must be a dict")
    out = {}
    for k, v in hp.items():
        if k not in HP_RULES:
            raise SystemExit(f"HP: key {k!r} cannot be changed (allowed: {', '.join(HP_RULES)})")
        typ, *lim = HP_RULES[k]
        try:
            v = typ(v)
        except (TypeError, ValueError):
            raise SystemExit(f"HP[{k!r}] = {v!r}: must be {typ.__name__}")
        if typ is str:
            if v not in lim[0]:
                raise SystemExit(f"HP[{k!r}] = {v!r}: allowed {lim[0]}")
        elif not (lim[0] <= v <= lim[1]):
            raise SystemExit(f"HP[{k!r}] = {v}: outside {lim[0]}..{lim[1]}")
        out[k] = v
    return out


def new_net(*args):
    return (MAKE_NET or make_net4)(*args)
PLE_ROWS = 32_000                     # потоков × шагов за один проход при прогнозе (память видеокарты)


class Cat:
    """Два массива (T, F1) и (T, F2) одного инструмент-дня как один (T, F1+F2): склейка при чтении строк."""

    def __init__(self, x1, x2):
        if x1.shape[0] != x2.shape[0]:
            raise ValueError(f"в двух блоках разное число строк: {x1.shape[0]} и {x2.shape[0]}")
        self.x1, self.x2 = x1, x2
        self.shape = (x1.shape[0], x1.shape[1] + x2.shape[1])
        self.dtype = x1.dtype

    def __getitem__(self, key):
        return np.concatenate([np.asarray(self.x1[key]), np.asarray(self.x2[key]).astype(self.x1.dtype)], axis=-1)

    def __len__(self):
        return self.shape[0]


# ================================================================ сеть
def make_net4(nfeat, hidden, layers, cross="attn", cross_pos="end", heads=4, edges=None):
    """nfeat — число признаков (без one-hot). edges — (nfeat, bins+1) границы корзин или None."""
    import torch
    import torch.nn as nn

    class Cross(nn.Module):
        """Смешивание состояний 4 активов одного момента времени. o: (D·4, L, H), потоки идут днями по 4."""

        def __init__(self):
            super().__init__()
            if cross == "attn":
                self.norm = nn.LayerNorm(hidden)
                self.att = nn.MultiheadAttention(hidden, heads, batch_first=True)
                nn.init.zeros_(self.att.out_proj.weight)
                nn.init.zeros_(self.att.out_proj.bias)
            else:
                self.lin = nn.Linear(2 * hidden, hidden)
                self.out = nn.Linear(hidden, hidden)
                nn.init.zeros_(self.out.weight)
                nn.init.zeros_(self.out.bias)

        def forward(self, o, pres):
            S, L, H = o.shape
            D = S // NI
            z = o.reshape(D, NI, L, H)
            if cross == "attn":
                t = z.permute(0, 2, 1, 3).reshape(D * L, NI, H)
                q = self.norm(t)
                kpm = None
                if not bool(pres.all()):
                    kpm = (~pres)[:, None, :].expand(D, L, NI).reshape(D * L, NI)
                a, _ = self.att(q, q, q, key_padding_mask=kpm, need_weights=False)
                upd = a.reshape(D, L, NI, H).permute(0, 2, 1, 3)
            else:
                w = pres.to(z.dtype)[:, :, None, None]
                tot = (z * w).sum(1, keepdim=True)
                cnt = w.sum(1, keepdim=True)
                others = (tot - z * w) / (cnt - w).clamp(min=1.0)
                upd = self.out(torch.relu(self.lin(torch.cat([z, others], -1))))
            return (z + upd).reshape(S, L, H)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.ple = edges is not None
            nraw = nfeat + NI
            nin = nraw
            if self.ple:
                e = torch.as_tensor(np.asarray(edges, np.float32))
                self.register_buffer("lo", e[:, :-1].contiguous())
                self.register_buffer("wd", (e[:, 1:] - e[:, :-1]).clamp(min=1e-4).contiguous())
                nin += nfeat * (e.shape[1] - 1)
            self.inp = nn.Linear(nin, hidden)
            self.grus = nn.ModuleList([nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers)])
            after = set()
            if cross != "none":
                if cross_pos in ("end", "both"):
                    after.add(layers - 1)
                if cross_pos in ("mid", "both") and layers > 1:
                    after.add(0)
            self.after = sorted(after)
            self.cross = nn.ModuleDict({str(i): Cross() for i in self.after})
            self.head = nn.Linear(hidden, 3)
            self.skip = nn.Linear(nraw, 3)

        def forward(self, x, oh, pres, hs=None):
            """x (S, L, F) float32, oh (S, 1, 4), pres (S/4, 4) bool; hs — список состояний слоёв."""
            xo = torch.cat([x, oh.expand(-1, x.shape[1], -1)], 2)
            if self.ple:
                e = x.unsqueeze(-1) - self.lo
                e.div_(self.wd).clamp_(0.0, 1.0)
                zin = torch.cat([e.flatten(2), xo], 2)
            else:
                zin = xo
            z = torch.relu(self.inp(zin))
            new = []
            for i, g in enumerate(self.grus):
                z, h = g(z, None if hs is None else hs[i])
                new.append(h)
                if i in self.after:
                    z = self.cross[str(i)](z, pres)
            return self.head(z) + self.skip(xo), new

    return Net()


def onehot_all(n_days):
    oh = np.tile(np.eye(NI, dtype=np.float32), (n_days, 1))
    return oh


def ple_edges(X, pres, bins, max_streams=200, step=97):
    """Границы корзин по квантилям трейна: строки каждой step-й точки из не более чем max_streams потоков."""
    ks = [k for k in range(len(X)) if pres[k // NI, k % NI]]
    ks = ks[::max(1, len(ks) // max_streams)]
    S = np.vstack([np.asarray(X[k][::step], np.float32) for k in ks])
    q = np.quantile(S, np.linspace(0, 1, bins + 1), axis=0).T.astype(np.float32)      # (F, bins+1)
    return np.ascontiguousarray(q)


def predict_days(nets, X, pres, dev, ple, days_per_pass=8, read_rows=12_000):
    """Среднее прогнозов сетей. X — список (T, F) длиной D·4 (потоки идут днями по 4), pres (D, 4).
    С диска читается блоками по read_rows строк (крупное чтение — меньше перемещений головки диска),
    в сеть подаётся кусками по chunk. → (D·4, T, 3) float32."""
    import torch
    S = len(X)
    D = S // NI
    out = np.zeros((S, T, 3), np.float32)
    for d0 in range(0, D, days_per_pass):
        d1 = min(d0 + days_per_pass, D)
        sl = slice(d0 * NI, d1 * NI)
        Xg = X[sl]
        n = len(Xg)
        chunk = 4000 if not ple else max(200, min(4000, PLE_ROWS // n))
        oh = torch.from_numpy(onehot_all(d1 - d0)).to(dev)[:, None, :]
        pr = torch.from_numpy(np.ascontiguousarray(pres[d0:d1])).to(dev)
        rr = max(chunk, (read_rows // chunk) * chunk)
        hs = [None] * len(nets)
        for net in nets:
            net.eval()
        with torch.no_grad():
            for b0 in range(0, T, rr):
                blk = gather(Xg, b0, rr)
                for s0 in range(b0, min(b0 + rr, T), chunk):
                    xb = torch.from_numpy(np.ascontiguousarray(blk[:, s0 - b0:s0 - b0 + chunk])).to(dev).float()
                    for i, net in enumerate(nets):
                        p, hs[i] = net(xb, oh, pr, hs[i])
                        out[sl, s0:s0 + chunk] += p.float().cpu().numpy() / len(nets)
    return out


def score_days(P, Y, pres):
    """Средняя по 12 клеткам дневная корреляция (только потоки, где инструмент есть)."""
    cell = {}
    for k in range(P.shape[0]):
        if not pres[k // NI, k % NI]:
            continue
        inst = TARGET_INSTRUMENTS[k % NI]
        for j, h in enumerate(HORIZONS):
            cell.setdefault((inst, h), []).append(day_corr(P[k, :, j], Y[k, :, j]))
    return float(np.mean([np.mean(v) for v in cell.values()]))


def train_net(X, Yn, pres, a, dev, seed, edges, stop_at=None, es=None, log=print):
    """X — список (T, F) длиной D·4, Yn (D·4, T, 3) нормированные (NaN — нет таргета), pres (D, 4).
    es = (Xe, Ye, pres_e) — ранняя остановка; stop_at — остановиться после этой эпохи (этап val)."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(X)
    D = S // NI
    F = X[0].shape[1]
    net = new_net(F, a.hidden, a.layers, a.cross, a.cross_pos, a.heads, edges).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps_ep = math.ceil(T / a.chunk)
    total = steps_ep * a.epochs
    gd = max(1, a.days_per_group)
    groups = [(g * NI, min(g + gd, D) * NI) for g in range(0, D, gd)]             # границы потоков группы
    ohs = [torch.from_numpy(onehot_all((e - s) // NI)).to(dev)[:, None, :] for s, e in groups]
    prs = [torch.from_numpy(np.ascontiguousarray(pres[s // NI:e // NI])).to(dev) for s, e in groups]
    best = (-np.inf, None, 0)
    bad, hist, step = 0, [], 0
    last = stop_at or a.epochs
    lr = a.lr
    for ep in range(1, last + 1):
        net.train()
        t0 = time.time()
        hs = [None] * len(groups)
        z = torch.zeros(S, 3, dtype=torch.float64, device=dev)
        st = [z.clone() for _ in range(6)]           # n, Σp, Σy, Σp², Σy², Σpy по потокам
        tot, cnt = 0.0, 0
        buf, b0 = None, -1
        bufl = a.chunk * max(1, a.buf // a.chunk)
        for s0 in range(0, T, a.chunk):
            if buf is None or s0 >= b0 + bufl:
                b0 = s0
                buf = gather(X, b0, bufl)
            lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(step, total) / total)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            step += 1
            for gi, (gs, ge) in enumerate(groups):
                xb = torch.from_numpy(np.ascontiguousarray(buf[gs:ge, s0 - b0:s0 - b0 + a.chunk])).to(dev).float()
                yb = torch.from_numpy(np.ascontiguousarray(Yn[gs:ge, s0:s0 + a.chunk])).to(dev)
                m = torch.isfinite(yb)
                y0 = torch.where(m, yb, torch.zeros_like(yb))
                mf = m.float()
                p, h = net(xb, ohs[gi], prs[gi], hs[gi])
                mse = ((p - y0) ** 2 * mf).sum() / mf.sum().clamp(min=1)
                pd, yd, md = p.double() * mf.double(), y0.double(), mf.double()
                sl = slice(gs, ge)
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
                hs[gi] = [x.detach() for x in h]
                for j, v in enumerate((N, SP, SY, SPP, SYY, SPY)):
                    st[j][sl] = v.detach()
                tot += float(mse.detach())
                cnt += 1
        msg = f"  сид {seed}, эпоха {ep}: MSE {tot / cnt:.4f}, шаг {lr:.1e}, {time.time() - t0:.0f} с"
        if es is not None:
            Xe, Ye, pe = es
            sc = score_days(predict_days([net], Xe, pe, dev, edges is not None), Ye, pe)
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
def export_model(nets, ST, feats, out_dir, name, tag, pstd, train, arch):
    """Сети torch → models/<имя>/gru4.npz (веса, нормировка, архитектура) + model.json, как у остальных моделей.
    kind = тег прогона (gru4e5, gru4o6, …): по нему ensemble.py build сверяет участника с весами."""
    from experiment import save_model_meta
    from gru4np import GRU4Numpy
    os.makedirs(out_dir, exist_ok=True)
    g = GRU4Numpy.from_state_dicts([n.state_dict() for n in nets], ST, feats, arch)
    g.save(os.path.join(out_dir, "gru4.npz"))
    meta = save_model_meta(feats)
    meta.update({"type": "gru4", "kind": tag, "name": name, "train": train, "precision": "float64", "file": "gru4.npz",
                 "inst_index": {i: k for k, i in enumerate(TARGET_INSTRUMENTS)}, "pred_std": pstd,
                 "feat_id": f"{tag}_{len(feats)}", **arch, "seeds": len(nets)})
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return os.path.join(out_dir, "model.json")


def export_model_torch(nets, ST, ST2, feats, feats2, edges, out_dir, name, tag, pstd, train, arch, net_file, net_sha):
    """Сети, которых нет в numpy-версии (сеть из файла агента; gru4v7 с двумя блоками признаков), → models/<имя>/:
    net.py (текст сети: копия файла агента или make_net4), gru4t.pt (веса по сидам), gru4t.npz (нормировка обоих
    блоков, границы корзин, списки признаков), model.json (type gru4t). predict.py считает их на torch (CPU)."""
    import inspect
    import torch
    from experiment import save_model_meta
    os.makedirs(out_dir, exist_ok=True)
    if net_file:
        shutil.copyfile(net_file, os.path.join(out_dir, "net.py"))
    else:
        with open(os.path.join(out_dir, "net.py"), "w", encoding="utf-8") as f:
            f.write("# make_net4 из gru4.py (без изменений)\nimport numpy as np\n\nNI = 4\n\n\n"
                    + inspect.getsource(make_net4) + "\n\nmake_net = make_net4\n")
    with open(os.path.join(out_dir, "net.py"), "rb") as f:
        sha = hashlib.sha1(f.read()).hexdigest()[:12]
    if net_file and net_sha and sha != net_sha:
        raise SystemExit(f"{net_file}: файл сети изменился ({sha} ≠ {net_sha})")
    torch.save({"seeds": [{k: v.detach().cpu() for k, v in n.state_dict().items()} for n in nets]},
               os.path.join(out_dir, "gru4t.pt"))
    z = {"feats": np.array(feats), "feats2": np.array(list(feats2)),
         "edges": np.zeros((0, 0), np.float32) if edges is None else np.asarray(edges, np.float32)}
    for i in TARGET_INSTRUMENTS:
        for k in ("lo", "hi", "mu", "sd"):
            z[f"norm|{i}|{k}"] = np.asarray(ST[i][k], np.float64)
            if ST2 is not None:
                z[f"norm2|{i}|{k}"] = np.asarray(ST2[i][k], np.float64)
    np.savez(os.path.join(out_dir, "gru4t.npz"), **z)
    fa = list(feats) + list(feats2)
    meta = save_model_meta(fa)
    meta.update({"type": "gru4t", "kind": tag, "name": name, "train": train, "precision": "float64",
                 "file": "gru4t.pt", "norm_file": "gru4t.npz", "net_file": "net.py", "net_sha": sha,
                 "n_main": len(feats), "inst_index": {i: k for k, i in enumerate(TARGET_INSTRUMENTS)},
                 "pred_std": pstd, "feat_id": f"{tag}_{len(fa)}", **arch, "seeds": len(nets)})
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return os.path.join(out_dir, "model.json")


# ================================================================ данные по дням
def day_feat_job(job):
    """Все 4 инструмента одного дня (для дней, которых нет на диске): [(X, Y) или (None, None)] × 4."""
    data_dir, block, d, idx, ST, clip = job[:6]
    b2 = job[6] if len(job) > 6 else None          # (block2, idx2, ST2) или None
    out = []
    for inst in TARGET_INSTRUMENTS:
        _, _, X, Y = feat_job((data_dir, block, inst, d, idx, ST[inst], clip))
        if X is not None and b2 is not None:
            _, _, X2, _ = feat_job((data_dir, b2[0], inst, d, b2[1], b2[2][inst], clip))
            X = None if X2 is None else np.hstack([X, X2])
            if X is None:
                Y = None
        out.append((X, Y))
    return d, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["int", "val", "final"], required=True)
    ap.add_argument("--data-dir", default=r"D:\hft\data")
    ap.add_argument("--cache-dir", default=r"D:\hft\cache")
    ap.add_argument("--work", default=r"D:\hft\gru3_data", help="данные полной сетки (общие с gru3)")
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
    ap.add_argument("--cross", choices=["none", "mean", "attn"], default="attn")
    ap.add_argument("--cross-pos", choices=["end", "mid", "both"], default="end")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ple-bins", type=int, default=32, help="0 — без кусочно-линейного кодирования")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=10, help="длина косинусного спада и максимум эпох")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--days-per-group", type=int, default=40, help="дней в одной группе (×4 потока; память видеокарты)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--buf", type=int, default=12_000, help="строк за одно чтение с диска при обучении (×600 потоков × 105 × 2 байта)")
    ap.add_argument("--max-pred-days", type=int, default=0)
    ap.add_argument("--no-predict", action="store_true", help="только обучение и оценка на днях ранней остановки")
    ap.add_argument("--from-models", action="store_true",
                    help="не обучать: взять сохранённые сети models\\<имя>_s<сид>.pt и сразу сделать прогноз")
    ap.add_argument("--tag", default="gru4")
    ap.add_argument("--norm-tag", default="gru3", help="чья нормировка (должна совпадать с данными в --work)")
    ap.add_argument("--name", default=None, help="по умолчанию int21_<tag> / val21_<tag> / fin21_<tag>")
    ap.add_argument("--valid", nargs=2, default=list(VALID))
    ap.add_argument("--internal", nargs=2, default=list(INTERNAL_VALID))
    ap.add_argument("--train-end", default=None)
    ap.add_argument("--block2", default="", help="второй блок признаков (например v7); пусто — как раньше")
    ap.add_argument("--feats2", default="", help="файл со списком признаков второго блока (по одному в строке)")
    ap.add_argument("--work2", default="", help="папка данных полной сетки для второго блока")
    ap.add_argument("--norm-tag2", default="", help="имя нормировки второго блока (results/<имя>_norm.npz)")
    ap.add_argument("--net-file", default="", help="файл сети с make_net(...) и HP (autoresearch); пусто — make_net4")
    ap.add_argument("--research", action="store_true",
                    help="короткая попытка autoresearch: ровно --epochs эпох, оценка по дням → results/<tag>_research.json")
    a = ap.parse_args()
    if a.stage == "final":
        # настройки сети, данных и обучения — те же, что на этапе int этого тега (их не нужно повторять в команде);
        # сеть из файла и второй блок признаков тоже берутся оттуда (29.11: финал для сетей агента и gru4v7)
        mp = os.path.join(a.results, f"{a.tag}_int_meta.json")
        if not os.path.isfile(mp):
            raise SystemExit(f"нет {mp} — сначала --stage int с тем же --tag")
        with open(mp) as f:
            ma = json.load(f)["args"]
        for k in ("cross", "cross_pos", "ple_bins", "hidden", "layers", "heads", "lr", "chunk", "epochs", "patience",
                  "block", "norm_tag", "work", "block2", "feats2", "work2", "norm_tag2", "net_file"):
            if k in ma:
                setattr(a, k, ma[k])
    if a.block2 and not (a.feats2 and a.work2 and a.norm_tag2):
        raise SystemExit("--block2 требует --feats2, --work2 и --norm-tag2")
    global MAKE_NET
    net_sha, hp_msg = "", ""
    if a.net_file:
        MAKE_NET, hp, net_sha = load_net_file(a.net_file)
        for k, v in hp.items():
            setattr(a, k, v)
        hp_msg = f"; сеть из {a.net_file} ({net_sha})" + (f", HP {hp}" if hp else "")
    if a.research and (a.stage != "int" or a.from_models):
        raise SystemExit("--research — только с --stage int (и без --from-models)")
    import torch
    from experiment import save_day_preds          # сразу: ошибка импорта должна всплыть до обучения, а не после
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    name = a.name or {"int": f"int21_{a.tag}", "val": f"val21_{a.tag}", "final": f"fin21_{a.tag}"}[a.stage]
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
    feats2, idx2 = [], None
    if a.block2:
        names2 = cached_names(a.cache_dir, a.block2)
        if names2 is None:
            raise SystemExit(f"в кэше нет блока {a.block2}")
        with open(a.feats2, encoding="utf-8") as f:
            feats2 = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        bad = [f for f in feats2 if f not in names2]
        if bad:
            raise SystemExit(f"{a.feats2}: нет в блоке {a.block2}: {bad[:5]}")
        if set(feats2) & set(feats):
            raise SystemExit(f"признаки второго блока повторяют основные: {sorted(set(feats2) & set(feats))[:5]}")
        idx2 = np.array([names2.index(f) for f in feats2])
    log(f"[{name}] признаков {len(feats)} ({a.block}), GRU {a.layers}×{a.hidden}, связь активов: {a.cross}"
        f"{'' if a.cross == 'none' else ' (' + a.cross_pos + ')'}, корзин кодирования: {a.ple_bins}, "
        f"шаг {a.lr} (косинус, {a.epochs} эп.), кусок {a.chunk}, сиды {a.seeds}, устройство {dev}{hp_msg}")

    # ---------- нормировка (та же, что у данных на диске)
    def norm_stats(tag, block, fl):
        stp_ = os.path.join(a.results, f"{tag}_norm.npz")
        if os.path.isfile(stp_):
            z = np.load(stp_, allow_pickle=True)
            if list(z["feats"]) != fl:
                raise SystemExit(f"{stp_}: другой набор признаков, чем сейчас ({len(z['feats'])} против {len(fl)}). "
                                 f"Для нового набора задайте новые --norm-tag и --work.")
            return (stp_, {i: {k: z[f"{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS},
                    {i: z[f"{i}|ys"] for i in TARGET_INSTRUMENTS})
        st_, ys_ = {}, {}
        tr_days = dates(TRAIN[0], "2026-04-30")
        pick = tr_days[::max(1, len(tr_days) // 40)]
        out = {"feats": np.array(fl)}
        for inst in TARGET_INSTRUMENTS:
            Xs, Ys = [], []
            for d in pick:
                got = load_day(a.cache_dir, block, inst, d, fl)
                if got is not None:
                    Xs.append(got[0].astype(np.float64))
                    Ys.append(clip_y32(got[1], inst, clip).astype(np.float64))
            Xa, Ya = np.vstack(Xs), np.vstack(Ys)
            lo, hi = np.nanquantile(Xa, 0.001, 0), np.nanquantile(Xa, 0.999, 0)
            Xc = np.clip(Xa, lo, hi)
            mu, sd = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
            sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
            st_[inst] = {"lo": np.nan_to_num(lo, nan=-np.inf), "hi": np.nan_to_num(hi, nan=np.inf),
                         "mu": np.nan_to_num(mu), "sd": sd}
            ys_[inst] = np.nanstd(Ya, 0)
            for k, v in st_[inst].items():
                out[f"{inst}|{k}"] = v
            out[f"{inst}|ys"] = ys_[inst]
        np.savez(stp_, **out)
        log(f"  статистики нормировки по {len(pick)} дн. кэша трейна → {stp_}")
        return stp_, st_, ys_

    stp, ST, YS = norm_stats(a.norm_tag, a.block, feats)
    feats_all, b2job, stp2 = list(feats), None, None
    if a.block2:
        stp2, ST2, _ = norm_stats(a.norm_tag2, a.block2, feats2)
        feats_all = feats + feats2
        b2job = (a.block2, idx2, ST2)
        log(f"  второй блок {a.block2}: {len(feats2)} признаков из {a.work2}; всего на входе {len(feats_all)}")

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

    # ---------- данные полной сетки: досчитать, чего нет (ничего не удаляем)
    jobs = [(a.data_dir, a.block, inst, d, idx, ST[inst], clip, a.work) for d in sorted(need) for inst in TARGET_INSTRUMENTS]
    todo = [j for j in jobs if not os.path.isfile(paths(a.work, j[2], j[3])[0])]
    os.makedirs(a.work, exist_ok=True)
    free = shutil.disk_usage(a.work).free / 1e9
    est = len(todo) * T * len(feats) * 2 / 1e9
    log(f"  признаки на полной сетке: есть {len(jobs) - len(todo)} инструмент-дней из {len(jobs)}, "
        f"досчитать {len(todo)} (≈ {est:.1f} ГБ, свободно {free:.1f} ГБ), процессов {a.workers}")
    if free < est * 1.05 + 3:
        raise SystemExit("не хватает места на диске для данных полной сетки (уменьшите --train-days или освободите место)")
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

    if a.block2:
        jobs2 = [(a.data_dir, a.block2, inst, d, idx2, ST2[inst], clip, a.work2) for d in sorted(need)
                 for inst in TARGET_INSTRUMENTS]
        todo2 = [j for j in jobs2 if not os.path.isfile(paths(a.work2, j[2], j[3])[0])]
        os.makedirs(a.work2, exist_ok=True)
        free2 = shutil.disk_usage(a.work2).free / 1e9
        est2 = len(todo2) * T * (len(feats2) * 2 + 12) / 1e9
        log(f"  второй блок на полной сетке: есть {len(jobs2) - len(todo2)} из {len(jobs2)}, досчитать {len(todo2)} "
            f"(≈ {est2:.1f} ГБ, свободно {free2:.1f} ГБ в {a.work2})")
        if free2 < est2 * 1.05 + 2:
            raise SystemExit(f"не хватает места в {a.work2} для второго блока")
        tb = time.time()
        if todo2:
            with Pool(a.workers) as pool:
                for k, (inst, d, stt) in enumerate(pool.imap_unordered(build_job, todo2), 1):
                    if stt not in ("ok", "есть"):
                        log(f"    {inst} {d}: {stt}")
                    if k % 40 == 0 or k == len(todo2):
                        el = time.time() - tb
                        print(f"    второй блок {k}/{len(todo2)}  прошло {el / 60:.0f} мин, "
                              f"осталось ≈ {el / k * (len(todo2) - k) / 60:.0f} мин", flush=True)

    ZERO = np.zeros((T, len(feats_all)), np.float16)

    def have_day(i, d):
        ok = os.path.isfile(paths(a.work, i, d)[0]) and os.path.isfile(paths(a.work, i, d)[1])
        return ok and (not a.block2 or os.path.isfile(paths(a.work2, i, d)[0]))

    def load_x(i, d, mmap=True):
        x = np.load(paths(a.work, i, d)[0], mmap_mode="r" if mmap else None)
        if not a.block2:
            return x
        x2 = np.load(paths(a.work2, i, d)[0], mmap_mode="r" if mmap else None)
        return Cat(x, x2) if mmap else np.hstack([x, x2.astype(x.dtype)])

    def open_days(days):
        """→ X (список D·4 массивов), Y (D·4, T, 3) с NaN у отсутствующих, pres (D, 4), дни."""
        X, Ys, pres, kept = [], [], [], []
        for d in days:
            have = [have_day(i, d) for i in TARGET_INSTRUMENTS]
            if not any(have):
                continue
            for i, h in zip(TARGET_INSTRUMENTS, have):
                if h:
                    X.append(load_x(i, d))
                    Ys.append(np.load(paths(a.work, i, d)[1]))
                else:
                    X.append(ZERO)
                    Ys.append(np.full((T, 3), np.nan, np.float32))
            pres.append(have)
            kept.append(d)
        if not kept:
            raise SystemExit("нет данных полной сетки для выбранных дней")
        return X, np.stack(Ys), np.array(pres, bool), kept

    X, Y, pres, tdays = open_days(train_days)
    rows_ms = np.arange(T) * 500 + DELAY_MS + MAX_H_MS
    if tdays[-1] == train_days[-1]:                        # таргеты, уходящие в следующий период, не учим
        Y[-NI:, rows_ms >= 86_400_000] = np.nan
    ys = np.stack([YS[i] for i in TARGET_INSTRUMENTS]).astype(np.float32)        # (4, 3)
    Yn = (Y / np.tile(ys, (len(tdays), 1))[:, None, :]).astype(np.float32)
    del Y
    miss = int((~pres).sum())
    log(f"  трейн: {len(tdays)} дн. × 4 потока" + (f" (нет данных у {miss} инструмент-дней)" if miss else "") +
        f", {(time.time() - t0) / 60:.0f} мин")

    edges = None
    if a.ple_bins > 0:
        edges = ple_edges(X, pres, a.ple_bins)
        log(f"  кодирование: {a.ple_bins} корзин на признак, вход сети {len(feats_all) * (a.ple_bins + 1) + NI}")

    meta_p = os.path.join(a.results, f"{a.tag}_int_meta.json")
    nets = []
    if a.from_models:
        # обученные сети уже сохранены (прошлый запуск упал после обучения) — грузим и идём к прогнозу
        if not os.path.isfile(meta_p):
            raise SystemExit(f"нет {meta_p} — модели этапа int не обучались")
        with open(meta_p) as f:
            mj = json.load(f)
        a.seeds = list(mj["seeds"])
        for sd in a.seeds:
            pt = os.path.join(a.models, f"{name}_s{sd}.pt")
            if not os.path.isfile(pt):
                raise SystemExit(f"нет {pt}")
            net = new_net(len(feats_all), a.hidden, a.layers, a.cross, a.cross_pos, a.heads, edges).to(dev)
            net.load_state_dict(torch.load(pt, map_location=dev))
            nets.append(net)
            log(f"  сид {sd}: загружена готовая сеть {pt}")
    elif a.research:
        Xe, Ye, pe, edays = open_days(es_days)
        tt = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for sd in a.seeds:
            net, _, _ = train_net(X, Yn, pres, a, dev, sd, edges, stop_at=a.epochs, log=log)
            nets.append(net)
        train_min = (time.time() - tt) / 60
        P = predict_days(nets, Xe, pe, dev, edges is not None)
        finite = bool(np.isfinite(P).all())
        cells = np.full((len(edays), NI, 3), np.nan)
        for di in range(len(edays)):
            for q in range(NI):
                if pe[di, q]:
                    for j in range(3):
                        cells[di, q, j] = day_corr(P[di * NI + q, :, j], Ye[di * NI + q, :, j])
        sc = float(np.mean(np.nanmean(cells, 0)))
        # прогноз на каждой 5-й точке (как прогнозы внутренней проверки в D:\hft\preds\internal) — для оценки
        # «насколько вырастет ансамбль» в autoresearch_gru.py
        Pt = np.full((len(edays), NI, len(range(0, T, 5)), 3), np.nan, np.float32)
        for di in range(len(edays)):
            for q in range(NI):
                if pe[di, q]:
                    Pt[di, q] = P[di * NI + q, ::5]
        np.savez_compressed(os.path.join(a.results, f"{a.tag}_research_preds.npz"), P=Pt.astype(np.float16),
                            days=np.array(edays))
        out = {"tag": a.tag, "score_all": sc, "finite": finite, "days": edays,
               "cells": [[[None if not np.isfinite(v) else round(float(v), 6) for v in r] for r in dd] for dd in cells],
               "train_min": round(train_min, 1), "total_min": round((time.time() - t0) / 60, 1),
               "params": int(sum(p.numel() for p in nets[0].parameters())),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0,
               "hp": {k: getattr(a, k) for k in HP_RULES}, "epochs": a.epochs, "train_days": len(tdays),
               "seeds": a.seeds, "net_file": a.net_file, "net_sha": net_sha}
        rp = os.path.join(a.results, f"{a.tag}_research.json")
        with open(rp, "w") as f:
            json.dump(out, f)
        log(f"ИТОГ ПОПЫТКИ [{a.tag}]: {sc:.4f} на {len(edays)} дн. ранней остановки"
            f"{'' if finite else ' (в прогнозе NaN/inf!)'}, обучение {train_min:.0f} мин → {rp}")
        report_p = os.path.join(a.results, f"{a.tag}_research_log.txt")
        with open(report_p, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")
        return
    elif a.stage == "int":
        Xe, Ye, pe, _ = open_days(es_days)
        eps, hists = [], []
        for sd in a.seeds:
            net, be, hist = train_net(X, Yn, pres, a, dev, sd, edges, es=(Xe, Ye, pe), log=log)
            nets.append(net)
            eps.append(be)
            hists.append(hist)
        sc = score_days(predict_days(nets, Xe, pe, dev, edges is not None), Ye, pe)
        log(f"  среднее {len(nets)} сетей на днях ранней остановки: {sc:.4f}")
        log(f"ИТОГ РАННЕЙ ОСТАНОВКИ [{a.tag}] cross={a.cross}/{a.cross_pos} ple={a.ple_bins} "
            f"дней трейна {len(tdays)}: {sc:.4f}")
        with open(meta_p, "w") as f:
            json.dump({"best_epochs": eps, "seeds": a.seeds, "hist": hists, "es_score": sc, "args": vars(a),
                       "feats": feats_all, "net_sha": net_sha}, f, indent=1)
        del Xe, Ye
    else:
        if not os.path.isfile(meta_p):
            raise SystemExit(f"нет {meta_p} — сначала --stage int")
        with open(meta_p) as f:
            mj = json.load(f)
        if mj.get("net_sha", "") != net_sha:
            raise SystemExit(f"сеть не та, что на этапе int: файл {a.net_file or 'make_net4'} ({net_sha or '—'}), "
                             f"а на этапе int — {mj.get('net_sha') or 'make_net4'}")
        if mj.get("feats", feats) != feats_all:
            raise SystemExit("набор признаков не тот, что на этапе int (проверьте --block2/--feats2/--drop)")
        for k in ("cross", "cross_pos", "ple_bins", "hidden", "layers", "heads"):
            if mj["args"].get(k) != getattr(a, k):
                raise SystemExit(f"--{k.replace('_', '-')} = {getattr(a, k)}, а на этапе int было {mj['args'].get(k)}")
        a.seeds = list(mj["seeds"])
        for sd, be in zip(mj["seeds"], mj["best_epochs"]):
            log(f"  сид {sd}: эпох {be} (выбрано на внутренней проверке)")
            net, _, _ = train_net(X, Yn, pres, a, dev, sd, edges, stop_at=be, log=log)
            nets.append(net)
    for sd, net in zip(a.seeds, nets):
        torch.save(net.state_dict(), os.path.join(a.models, f"{name}_s{sd}.pt"))
    with open(os.path.join(a.models, f"{name}_arch.json"), "w") as f:
        json.dump({"nfeat": len(feats_all), "hidden": a.hidden, "layers": a.layers, "cross": a.cross,
                   "cross_pos": a.cross_pos, "heads": a.heads, "ple_bins": a.ple_bins, "feats": feats_all,
                   "norm": stp, "block2": a.block2, "feats2": feats2, "norm2": stp2,
                   "seeds": a.seeds, "tag": a.tag, "net_file": a.net_file, "net_sha": net_sha}, f, indent=1)
    arch = {"hidden": a.hidden, "layers": a.layers, "cross": a.cross, "cross_pos": a.cross_pos, "heads": a.heads,
            "ple_bins": a.ple_bins}

    def report():
        with open(os.path.join(a.results, f"{name}_report.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")

    if a.no_predict and a.stage != "final":
        log(f"  --no-predict: прогнозы не сохраняю ({(time.time() - t0) / 60:.0f} мин)")
        report()
        return

    # ---------- масштаб прогноза: std на последних днях трейна
    ntail = max(2, len(tdays) // 10)
    Pt = predict_days(nets, X[-ntail * NI:], pres[-ntail:], dev, edges is not None)
    pstd = {}
    for q, inst in enumerate(TARGET_INSTRUMENTS):
        ks = [k for k in range(q, ntail * NI, NI) if pres[len(tdays) - ntail + k // NI, q]]
        if ks:
            pstd[inst] = {h: float(np.std(Pt[ks, :, j])) for j, h in enumerate(HORIZONS)}
    with open(os.path.join(a.results, f"{name}_predstd.json"), "w") as f:
        json.dump({**pstd, "_kind": a.tag, "_feat": f"{a.tag}_{len(feats_all)}"}, f, indent=1)
    del Yn, Pt, X
    if a.stage == "final":
        if a.net_file or a.block2:
            mj = export_model_torch(nets, ST, ST2 if a.block2 else None, feats, feats2, edges,
                                    os.path.join(a.models, name), name, a.tag, pstd, [train_days[0], train_days[-1]],
                                    arch, a.net_file, net_sha)
            log(f"  модель для predict.py (torch, CPU): {mj}")
        else:
            mj = export_model(nets, ST, feats, os.path.join(a.models, name), name, a.tag, pstd,
                              [train_days[0], train_days[-1]], arch)
            log(f"  модель для predict.py (numpy): {mj}")
        log(f"\nГОТОВО: {name}, трейн {train_days[0]}..{train_days[-1]}, {(time.time() - t0) / 60:.0f} мин")
        report()
        return

    # ---------- прогноз (днями: все 4 инструмента вместе)
    rows_rep = []
    if a.stage == "int":
        pdir, days_p, rows_keep = a.preds_int, hold, np.arange(0, T, 5)
    else:
        pdir, days_p, rows_keep = a.preds_val, dates(*a.valid), None
    if a.max_pred_days:
        days_p = days_p[:a.max_pred_days]
    log(f"  прогноз на {len(days_p)} днях")

    def handle(batch):
        """batch: список (день, [(X, Y) или (None, None)] × 4)."""
        Xl, pr = [], []
        for _, items in batch:
            pr.append([x is not None for x, _ in items])
            Xl += [ZERO if x is None else x for x, _ in items]
        pr = np.array(pr, bool)
        Pb = predict_days(nets, Xl, pr, dev, edges is not None)
        for b, (d, items) in enumerate(batch):
            for q, inst in enumerate(TARGET_INSTRUMENTS):
                Yd = items[q][1]
                if Yd is None:
                    continue
                P = Pb[b * NI + q]
                P, Yk = (P, Yd) if rows_keep is None else (P[rows_keep], Yd[rows_keep])
                save_day_preds(pdir, name, inst, d, P, Yk)
                for j, h in enumerate(HORIZONS):
                    rows_rep.append((inst, h, day_corr(P[:, j], Yk[:, j])))

    def from_disk(d):
        items = []
        for i in TARGET_INSTRUMENTS:
            items.append((load_x(i, d, mmap=False), np.load(paths(a.work, i, d)[1])) if have_day(i, d) else (None, None))
        return items

    def from_cache(d):
        items = []
        for i in TARGET_INSTRUMENTS:
            got = load_day(a.cache_dir, a.block + ("+" + a.block2 if a.block2 else ""), i, d, feats_all)
            if got is None:
                items.append((None, None))
                continue
            Xd, Y32, rws = got
            if len(rws) != T:
                raise SystemExit(f"{i} {d}: день валидации в кэше прорежен")
            Xn = normalize(Xd[:, :len(feats)], ST[i])
            if a.block2:
                Xn = np.hstack([Xn, normalize(Xd[:, len(feats):], ST2[i])])
            items.append((Xn, clip_y32(Y32, i, clip)))
        return items

    batch = []

    def push(d, items):
        if any(x is not None for x, _ in items):
            batch.append((d, items))
        if len(batch) == 4:
            handle(batch)
            batch.clear()

    if a.stage == "val":
        for k, d in enumerate(days_p, 1):
            push(d, from_cache(d))
            if k % 10 == 0:
                print(f"    прогноз: {k}/{len(days_p)} дн., {(time.time() - t0) / 60:.0f} мин", flush=True)
    else:
        stored = [d for d in days_p if any(have_day(i, d) for i in TARGET_INSTRUMENTS)]
        sset = set(stored)
        for d in stored:
            push(d, from_disk(d))
        rest = [d for d in days_p if d not in sset]
        if rest:
            jobs = [(a.data_dir, a.block, d, idx, ST, clip) + ((b2job,) if b2job else ()) for d in rest]
            with Pool(min(a.workers, 2)) as pool:           # день = 4 инструмента на полной сетке (~1.2 ГБ на процесс)
                for k, (d, items) in enumerate(pool.imap(day_feat_job, jobs), 1):
                    push(d, items)
                    if k % 5 == 0:
                        print(f"    прогноз: {k}/{len(rest)} дн. (считаю признаки), {(time.time() - t0) / 60:.0f} мин", flush=True)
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
    report()


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
