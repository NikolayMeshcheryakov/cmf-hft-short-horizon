"""Проверка файла сети для autoresearch ДО обучения (запускается отдельным процессом, ~1 мин).

Что проверяется (любой провал → попытка не обучается, агент получает текст ошибки — по-английски, он для модели):
  1. файл грузится, make_net строит сеть, HP в допустимых границах (gru4.HP_RULES);
  2. выход (S, L, 3) без NaN/inf, состояние — список тензоров (его можно отсоединить и передать дальше);
  3. ПРИЧИННОСТЬ ПО ВРЕМЕНИ: будущие входы (t ≥ 30) меняем — прогноз на t < 30 не должен измениться
     (в режиме eval и в режиме train с одинаковым случайным зерном — ловит и статистики по батчу);
  4. НЕЗАВИСИМОСТЬ ДНЕЙ: в одном батче несколько дней (потоки идут днями по 4); меняем день 1 целиком —
     прогноз дня 0 не должен измениться (иначе более поздний день подсказывает более раннему);
  5. КУСКИ = ЦЕЛОЕ: прогноз сразу на 96 шагов и кусками 40+56 с переданным состоянием совпадают
  Все проверки 3–5 — на сети со «встряхнутыми» весами: к каждому параметру добавлен шум. Иначе слой,
  инициализированный нулями (частый приём), прячет утечку: в попытке 23 (25.11) TCN-ветка смотрела на 6 шагов
  вперёд, но её выходной слой был нулевым — проверка на исходных весах её не видела.
     (при обучении день идёт кусками по chunk шагов, состояние переносится);
  6. обучение: шаг назад без NaN; скорость шага на видеокарте на настоящем размере батча (для оценки времени).

  py -3.13 check_net.py --net-file nets\\base.py --nfeat 105
  → последняя строка — JSON: {"ok": true/false, "error": "...", "params": ..., "ms_step": ..., "gpu_gb": ...}
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class Fail(Exception):
    pass


def close(a, b, what):
    a, b = a.detach().double(), b.detach().double()
    tol = 1e-4 + 1e-3 * float(b.abs().max())
    d = float((a - b).abs().max())
    if not math.isfinite(d) or d > tol:
        raise Fail(f"{what} (max difference {d:.3g}, tolerance {tol:.1g})")


def run(a):
    import torch
    from gru4 import NI, load_net_file, onehot_all
    mk, hp, sha = load_net_file(a.net_file)
    cfg = dict(hidden=a.hidden, layers=a.layers, cross=a.cross, cross_pos=a.cross_pos, heads=a.heads,
               ple_bins=a.ple_bins, chunk=a.chunk, lr=a.lr)
    cfg.update(hp)
    F = a.nfeat
    rng = np.random.default_rng(0)
    edges = None
    if cfg["ple_bins"] > 0:
        edges = np.sort(rng.normal(size=(F, cfg["ple_bins"] + 1)).astype(np.float32), axis=1)

    def build():
        torch.manual_seed(0)
        return mk(F, cfg["hidden"], cfg["layers"], cfg["cross"], cfg["cross_pos"], cfg["heads"], edges)

    net = build()
    if not isinstance(net, torch.nn.Module):
        raise Fail("make_net must return a torch.nn.Module")
    params = int(sum(p.numel() for p in net.parameters()))
    if params > a.max_params:
        raise Fail(f"{params:,} parameters, limit {a.max_params:,}")

    # ---- маленький батч на процессоре: 2 дня × 4 актива, у дня 1 нет PEPE (как в данных: поток из нулей)
    # встряхнуть веса: нулевые слои перестают прятать зависимости (утечка попытки 23)
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for prm in net.parameters():
            sd = float(prm.std()) if prm.numel() > 1 else 0.0
            prm.add_(torch.randn(prm.shape, generator=g) * max(0.05, 0.2 * sd))

    D, L, T0 = 2, 96, 48
    S = D * NI
    x = torch.from_numpy(rng.normal(size=(S, L, F)).astype(np.float32))
    x[S - 1] = 0.0
    oh = torch.from_numpy(onehot_all(D))[:, None, :]
    pres = torch.ones(D, NI, dtype=torch.bool)
    pres[1, NI - 1] = False

    def fwd(xx, hs=None, train=False, seed=1):
        net.train(train)
        torch.manual_seed(seed)
        out = net(xx, oh, pres, hs)
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            raise Fail("forward must return (pred, new_hs)")
        p, h = out
        if not isinstance(p, torch.Tensor) or tuple(p.shape) != (xx.shape[0], xx.shape[1], 3):
            raise Fail(f"pred must be a tensor of shape ({xx.shape[0]}, {xx.shape[1]}, 3), got "
                       f"{tuple(p.shape) if isinstance(p, torch.Tensor) else type(p).__name__}")
        if not isinstance(h, (list, tuple)) or not all(isinstance(t, torch.Tensor) for t in h):
            raise Fail("new_hs must be a list of tensors (the loop does [t.detach() for t in new_hs])")
        if not torch.isfinite(p).all():
            raise Fail("NaN/inf in the forecast")
        return p, list(h)

    with torch.no_grad():
        p0, _ = fwd(x)
        # 3. причинность по времени (eval)
        x2 = x.clone()
        x2[:, T0:] = torch.from_numpy(rng.normal(scale=5.0, size=(S, L - T0, F)).astype(np.float32))
        p2, _ = fwd(x2)
        close(p2[:, :T0], p0[:, :T0], f"LOOK-AHEAD: output at t<{T0} changes when inputs at t>={T0} change "
                                      "(check every convolution/shift: padding must be on the left only)")
        # 4. независимость дней (eval)
        x3 = x.clone()
        x3[NI:] = torch.from_numpy(rng.normal(scale=5.0, size=(S - NI, L, F)).astype(np.float32))
        p3, _ = fwd(x3)
        close(p3[:NI], p0[:NI], "DAYS MIXED: output of day 0 changes when inputs of day 1 (another date) change")
        # 5. куски = целое
        pa, ha = fwd(x[:, :40])
        pb, _ = fwd(x[:, 40:], [t.detach() for t in ha])
        close(torch.cat([pa, pb], 1), p0, "CHUNKS != WHOLE: running 40+56 steps with the state passed on differs "
                                          "from running 96 steps at once (memory not carried in new_hs?)")
        pa, ha = fwd(x[:, :1])
        pb, _ = fwd(x[:, 1:], [t.detach() for t in ha])
        close(torch.cat([pa, pb], 1), p0, "CHUNKS != WHOLE with a 1-step chunk")
        # 3–4 в режиме train (одинаковое зерно → одинаковый dropout): ловит статистики по батчу/времени
        q0, _ = fwd(x, train=True)
        q2, _ = fwd(x2, train=True)
        close(q2[:, :T0], q0[:, :T0], f"LOOK-AHEAD in train mode: output at t<{T0} depends on inputs at t>={T0} "
                                      "(normalisation over batch/time?)")
        q3, _ = fwd(x3, train=True)
        close(q3[:NI], q0[:NI], "DAYS MIXED in train mode (normalisation over the batch?)")

    # 6. шаг обучения
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    p, h = net(x, oh, pres, None)
    loss = (p ** 2).mean()
    loss.backward()
    if not all(torch.isfinite(t.grad).all() for t in net.parameters() if t.grad is not None):
        raise Fail("NaN/inf in gradients")
    opt.step()

    # скорость на видеокарте: батч как при обучении (days_per_group дней × 4 потока × chunk шагов)
    ms, gb = None, 0.0
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        net = build().to(dev)
        net.train()
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
        Dg, Lc = a.days_per_group, cfg["chunk"]
        xb = torch.randn(Dg * NI, Lc, F, device=dev)
        ohb = torch.from_numpy(onehot_all(Dg)).to(dev)[:, None, :]
        prb = torch.ones(Dg, NI, dtype=torch.bool, device=dev)
        torch.cuda.reset_peak_memory_stats()
        hs, ts = None, []
        for it in range(5):
            torch.cuda.synchronize()
            t0 = time.time()
            p, h = net(xb, ohb, prb, hs)
            loss = (p ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hs = [t.detach() for t in h]
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        ms = 1000 * float(np.median(ts[1:]))
        gb = torch.cuda.max_memory_allocated() / 1e9
    return {"ok": True, "error": "", "params": params, "ms_step": ms, "gpu_gb": round(gb, 2), "hp": hp, "sha": sha,
            "chunk": cfg["chunk"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net-file", required=True)
    ap.add_argument("--nfeat", type=int, required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--cross", default="attn")
    ap.add_argument("--cross-pos", default="end")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ple-bins", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--days-per-group", type=int, default=40)
    ap.add_argument("--max-params", type=int, default=30_000_000)
    a = ap.parse_args()
    try:
        res = run(a)
    except Fail as e:
        res = {"ok": False, "error": str(e)}
    except SystemExit as e:
        res = {"ok": False, "error": str(e)}
    except BaseException as e:                         # noqa: BLE001 — любую ошибку сети отдаём агенту текстом
        tb = traceback.format_exc().strip().splitlines()
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600] + " | " + " / ".join(tb[-4:])[:600]}
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
