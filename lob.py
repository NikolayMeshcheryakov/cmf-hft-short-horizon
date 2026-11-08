"""Нейросеть на сыром стакане (в духе DeepLOB): обучение (torch, GPU если есть) и прогноз (чистый numpy).

Вход в момент t (точка 500-мс сетки) — три части:
  1) окно котировок и сделок: последние W1=64 бара по 100 мс (6.4 с) × 7 каналов:
     путь средней цены относительно цены в t (б.п.), спред (б.п.), log(1+объём лучшего bid / ask),
     перекос лучших объёмов, log(1+объём покупок / продаж за бар);
  2) окно стакана: последние W2=16 снимков по 500 мс (8 с) × 22 канала: log(1 + объём) в 11 корзинах
     bid и 11 корзинах ask (таблица book);
  3) те же 76 признаков, что у остальных моделей (обрезка по квантилям трейна → стандартизация),
     + one-hot инструмента. С --lob-no-feats — только one-hot (чистый «сырой стакан»).
Каналы окон стандартизуются по каждому инструменту (среднее/std трейна), пропуски → 0, обрезка ±8.

Сеть (одна на 4 инструмента и 3 горизонта):
  котировки: 4 бара подряд → 32 (SiLU) → 4 таких куска подряд → 32 (SiLU)   — «свёртки» с шагом 4
  стакан:    22 канала → 32 (SiLU) на каждом снимке → 4 снимка подряд → 32 (SiLU)
  признаки:  → 128 (SiLU)
  всё вместе → 128 → 64 (SiLU) → 3 горизонта.  Около 80 тыс. параметров.
Лосс Huber на таргете / std дня (как у mlp/gru), Adam, ранняя остановка по дневной корреляции
на последних 10% дней трейна — считается ТЕМ ЖЕ numpy-прогнозом, что и в сдаче.

Причинность. Окно точки t состоит только из баров с меткой ≤ t (котировки протянуты вперёд, сделки —
бары (ts-100, ts]); первые точки дня берут хвост вчерашнего дня. Прогноз — float64 фиксированными
кусками по CHUNK строк от начала дня (последний дополняется нулями), каждая строка считается из своего
окна, поэтому обрезка данных в момент T не меняет прогнозов до T (проверяет causality_check.py).
"""
import os

import numpy as np

from common import BBO_MS, GRID_MS
from features import book_depth, ffill, prev_date, quotes_two_days, trades_two_days

LOB_VERSION = 1
W1, C1 = 64, 7          # окно котировок/сделок: баров по 100 мс × каналов
W2, C2 = 16, 22         # окно стакана: снимков по 500 мс × каналов
PATCH = 4               # «свёртка» с шагом 4 (два раза подряд для котировок, один — для стакана)
H1, HF, HD = 32, 128, (128, 64)
CHUNK = 4096
N100 = 86_400_000 // BBO_MS       # 864 000 баров по 100 мс в дне
N500 = 86_400_000 // GRID_MS      # 172 800 точек сетки
STEP = GRID_MS // BBO_MS          # 5
RET_CLIP = 500.0                  # б.п.: путь цены в окне обрезаем (сбойные котировки)
Z_CLIP = 8.0
LAYERS = ("a1", "a2", "c1", "c2", "e1", "d1", "d2", "d3")


def silu(z):
    return z / (1.0 + np.exp(-z))


# ==================================================================== сырые ряды
def raw_day(root, inst, date):
    """Ряды за вчера + сегодня. → (L1 (2·N100, 7) на 100-мс сетке, BK (2·N500, 22) на 500-мс сетке).
    Строка сегодняшнего бара/снимка i — N100 + i / N500 + i. Значения строки — только из данных
    с меткой ≤ её времени (quotes_two_days протягивает котировки вперёд, сделки — бары (ts-100, ts])."""
    _, bid, ask, bq, aq = quotes_two_days(root, inst, date)
    buy, sell = trades_two_days(root, inst, date)
    if len(bid) != 2 * N100 or len(buy) != 2 * N100:
        raise ValueError(f"{inst} {date}: неожиданная длина рядов {len(bid)} / {len(buy)}")
    with np.errstate(invalid="ignore", divide="ignore"):
        mid = 0.5 * (bid + ask)
        L1 = np.column_stack([np.log(mid), (ask - bid) / mid * 1e4, np.log1p(bq), np.log1p(aq),
                              (bq - aq) / (bq + aq), np.log1p(buy), np.log1p(sell)])
        parts = [book_depth(root, inst, d) for d in (prev_date(date), date)]
        B = np.vstack([p[0] for p in parts])
        A = np.vstack([p[1] for p in parts])
        BK = np.log1p(np.column_stack([ffill(B[:, j]) for j in range(B.shape[1])] +
                                      [ffill(A[:, j]) for j in range(A.shape[1])]))
    L1[~np.isfinite(L1)] = np.nan
    BK[~np.isfinite(BK)] = np.nan
    return L1, BK


def windows(L1, BK, rows):
    """Окна для строк сегодняшней 500-мс сетки rows. → (w1 (n, W1, C1), w2 (n, W2, C2)), float64.
    Канал 0 окна котировок — путь цены: (log mid бара − log mid в t) · 1e4."""
    rows = np.asarray(rows, np.int64)
    j = N100 + STEP * rows
    w1 = L1[j[:, None] + np.arange(-(W1 - 1), 1)]
    with np.errstate(invalid="ignore"):
        w1[:, :, 0] = np.clip((w1[:, :, 0] - w1[:, -1:, 0]) * 1e4, -RET_CLIP, RET_CLIP)
    w2 = BK[N500 + rows[:, None] + np.arange(-(W2 - 1), 1)]
    return w1, w2


def windows_job(root, inst, date, rows):
    """Для параллельной загрузки дней трейна: окна строк дня в float16."""
    L1, BK = raw_day(root, inst, date)
    w1, w2 = windows(L1, BK, rows)
    return w1.astype(np.float16), w2.astype(np.float16)


# ==================================================================== сеть: прогноз (numpy)
class LOBNumpy:
    """Готовая сеть (то, что лежит в lob.npz)."""

    def __init__(self, P, mu1, sd1, mu2, sd2, lo, hi, mean, std, n_inst, use_feats):
        f = lambda x: np.asarray(x, np.float64)
        self.P = {k: f(v) for k, v in P.items()}
        self.mu1, self.sd1, self.mu2, self.sd2 = f(mu1), f(sd1), f(mu2), f(sd2)
        self.lo, self.hi, self.mean, self.std = f(lo), f(hi), f(mean), f(std)
        self.n_inst, self.use_feats = int(n_inst), bool(use_feats)

    def save(self, path):
        np.savez(path, **{f"P_{k}": v for k, v in self.P.items()}, mu1=self.mu1, sd1=self.sd1,
                 mu2=self.mu2, sd2=self.sd2, lo=self.lo, hi=self.hi, mean=self.mean, std=self.std,
                 n_inst=np.array(self.n_inst), use_feats=np.array(int(self.use_feats)),
                 version=np.array(LOB_VERSION), shape=np.array([W1, C1, W2, C2, PATCH]))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        if int(z["version"]) != LOB_VERSION or list(z["shape"]) != [W1, C1, W2, C2, PATCH]:
            raise SystemExit(f"{path}: сеть другой версии lob.py — переобучите модель")
        P = {k[2:]: z[k] for k in z.files if k.startswith("P_")}
        return cls(P, z["mu1"], z["sd1"], z["mu2"], z["sd2"], z["lo"], z["hi"], z["mean"], z["std"],
                   int(z["n_inst"]), bool(int(z["use_feats"])))

    def _inputs(self, X, k, w1, w2):
        z1 = np.clip(np.nan_to_num((np.asarray(w1, np.float64) - self.mu1[k]) / self.sd1[k],
                                   nan=0.0, posinf=0.0, neginf=0.0), -Z_CLIP, Z_CLIP)
        z2 = np.clip(np.nan_to_num((np.asarray(w2, np.float64) - self.mu2[k]) / self.sd2[k],
                                   nan=0.0, posinf=0.0, neginf=0.0), -Z_CLIP, Z_CLIP)
        oh = np.zeros((len(z1), self.n_inst))
        oh[:, k] = 1.0
        if self.use_feats:
            Xf = np.nan_to_num(np.asarray(X, np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            f = np.hstack([(np.clip(Xf, self.lo, self.hi) - self.mean) / self.std, oh])
        else:
            f = oh
        return z1, z2, f

    def _forward(self, z1, z2, f):
        P, B = self.P, len(z1)
        lin = lambda x, n: x @ P[n + "W"] + P[n + "b"]
        h1 = silu(lin(z1.reshape(B, W1 // PATCH, PATCH * C1), "a1"))
        h1 = silu(lin(h1.reshape(B, W1 // PATCH ** 2, PATCH * H1), "a2")).reshape(B, -1)
        h2 = silu(lin(z2, "c1"))
        h2 = silu(lin(h2.reshape(B, W2 // PATCH, PATCH * H1), "c2")).reshape(B, -1)
        h3 = silu(lin(f, "e1"))
        h = silu(lin(np.hstack([h1, h2, h3]), "d1"))
        h = silu(lin(h, "d2"))
        return lin(h, "d3")

    def _chunked(self, n, make):
        """Куски по CHUNK строк от начала массива; последний дополняется нулями до CHUNK."""
        out = np.empty((n, 3))
        for s in range(0, n, CHUNK):
            e = min(n, s + CHUNK)
            z1, z2, f = make(s, e)
            pad = CHUNK - (e - s)
            if pad:
                z1 = np.concatenate([z1, np.zeros((pad,) + z1.shape[1:])])
                z2 = np.concatenate([z2, np.zeros((pad,) + z2.shape[1:])])
                f = np.concatenate([f, np.zeros((pad, f.shape[1]))])
            out[s:e] = self._forward(z1, z2, f)[:e - s]
        return out

    def predict_windows(self, X, k, w1, w2):
        """Окна уже посчитаны (дни трейна). → (n, 3)."""
        return self._chunked(len(w1), lambda s, e: self._inputs(X[s:e] if X is not None else None,
                                                                 k, w1[s:e], w2[s:e]))

    def predict_raw(self, X, k, L1, BK, rows):
        """Окна строятся из сырых рядов дня (raw_day) кусками. → (n, 3)."""
        rows = np.asarray(rows, np.int64)

        def make(s, e):
            w1, w2 = windows(L1, BK, rows[s:e])
            return self._inputs(X[s:e] if X is not None else None, k, w1, w2)
        return self._chunked(len(rows), make)


def init_params(n_f, n_inst, use_feats, rng):
    """Случайные веса тех же форм, что у torch-сети (для тестов и как образец форм)."""
    din_f = (n_f + n_inst) if use_feats else n_inst
    shapes = {"a1": (PATCH * C1, H1), "a2": (PATCH * H1, H1), "c1": (C2, H1), "c2": (PATCH * H1, H1),
              "e1": (din_f, HF), "d1": (H1 * (W1 // PATCH ** 2) + H1 * (W2 // PATCH) + HF, HD[0]),
              "d2": (HD[0], HD[1]), "d3": (HD[1], 3)}
    P = {}
    for n, (i, o) in shapes.items():
        P[n + "W"] = rng.standard_normal((i, o)) * np.sqrt(2.0 / i) * (0.1 if n == "d3" else 1.0)
        P[n + "b"] = np.zeros(o)
    return P


def channel_stats(W, K, n_inst, rng, n_sample=200_000):
    """Среднее и std каждого канала окна по каждому инструменту (по случайной подвыборке строк)."""
    C = W.shape[2]
    mu, sd = np.zeros((n_inst, C)), np.ones((n_inst, C))
    for k in range(n_inst):
        idx = np.flatnonzero(K == k)
        if not len(idx):
            continue
        idx = np.sort(rng.choice(idx, min(n_sample, len(idx)), replace=False))
        S = W[idx].astype(np.float64).reshape(-1, C)
        with np.errstate(invalid="ignore"):
            m, s = np.nanmean(S, 0), np.nanstd(S, 0)
        m[~np.isfinite(m)] = 0.0
        s[~(np.isfinite(s) & (s > 1e-9))] = 1.0
        mu[k], sd[k] = m, s
    return mu, sd


# ==================================================================== обучение (torch)
def train_lob(Wa, Wb, Xn, Y, M, K, use, es, n_inst, prep, use_feats=True, lr=1e-3, batch=4096, epochs=15,
              patience=3, delta=1.0, seed=0, log=print):
    """Wa (N, W1, C1) / Wb (N, W2, C2) float16 — окна; Xn (N, F) float16 — признаки, уже обрезанные и
    стандартизованные (prep = (lo, hi, mean, std)); Y (N, 3) таргет / std дня (пропуски = 0); M (N, 3)
    маска; K (N,) номер инструмента; use — номера строк, на которых учимся (без копий массивов).
    es — функция(net) → корреляция на днях остановки (или None). → (LOBNumpy лучшей эпохи, её оценка)."""
    rng = np.random.default_rng(seed)
    use = np.asarray(use, np.int64)
    Ku = np.full(len(K), -1)
    Ku[use] = K[use]                                   # статистики каналов — только по строкам обучения
    mu1, sd1 = channel_stats(Wa, Ku, n_inst, rng)
    mu2, sd2 = channel_stats(Wb, Ku, n_inst, rng)
    lo, hi, mean, std = prep
    N, F = len(use), Xn.shape[1]
    log(f"     lob: строк {N:,}, окна {W1}×{C1} (100 мс) и {W2}×{C2} (500 мс), "
        f"признаков {F if use_feats else 0} + {n_inst}")

    if os.environ.get("HFT_LOB_STUB"):          # автотест без torch: случайная сеть, путь данных тот же
        net = LOBNumpy(init_params(F, n_inst, use_feats, rng), mu1, sd1, mu2, sd2, lo, hi, mean, std,
                       n_inst, use_feats)
        score = es(net) if es is not None else 0.0
        log(f"     (HFT_LOB_STUB: без обучения) корреляция на днях остановки {score:.4f}")
        return net, score

    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"     устройство {dev}")
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
    tmu1, tsd1, tmu2, tsd2 = T(mu1), T(sd1), T(mu2), T(sd2)
    eye = torch.eye(n_inst, device=dev)
    din_f = (F + n_inst) if use_feats else n_inst

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            L = torch.nn.Linear
            self.a1, self.a2 = L(PATCH * C1, H1), L(PATCH * H1, H1)
            self.c1, self.c2 = L(C2, H1), L(PATCH * H1, H1)
            self.e1 = L(din_f, HF)
            self.d1 = L(H1 * (W1 // PATCH ** 2) + H1 * (W2 // PATCH) + HF, HD[0])
            self.d2, self.d3 = L(HD[0], HD[1]), L(HD[1], 3)
            with torch.no_grad():
                self.d3.weight.mul_(0.1)

        def forward(self, z1, z2, f):
            s = torch.nn.functional.silu
            B = z1.shape[0]
            h1 = s(self.a1(z1.reshape(B, W1 // PATCH, PATCH * C1)))
            h1 = s(self.a2(h1.reshape(B, W1 // PATCH ** 2, PATCH * H1))).reshape(B, -1)
            h2 = s(self.c1(z2))
            h2 = s(self.c2(h2.reshape(B, W2 // PATCH, PATCH * H1))).reshape(B, -1)
            h3 = s(self.e1(f))
            h = s(self.d1(torch.cat([h1, h2, h3], 1)))
            return self.d3(s(self.d2(h)))

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def snapshot():
        c = lambda t: t.detach().cpu().double().numpy()
        P = {}
        for n in LAYERS:
            layer = getattr(net, n)
            P[n + "W"], P[n + "b"] = c(layer.weight).T.copy(), c(layer.bias)
        return LOBNumpy(P, mu1, sd1, mu2, sd2, lo, hi, mean, std, n_inst, use_feats)

    def make_batch(idx):
        k = torch.as_tensor(K[idx], device=dev)
        z1 = (T(Wa[idx]) - tmu1[k][:, None, :]) / tsd1[k][:, None, :]
        z2 = (T(Wb[idx]) - tmu2[k][:, None, :]) / tsd2[k][:, None, :]
        z1 = torch.nan_to_num(z1, nan=0.0, posinf=0.0, neginf=0.0).clamp(-Z_CLIP, Z_CLIP)
        z2 = torch.nan_to_num(z2, nan=0.0, posinf=0.0, neginf=0.0).clamp(-Z_CLIP, Z_CLIP)
        f = torch.cat([T(Xn[idx]), eye[k]], 1) if use_feats else eye[k]
        return z1, z2, f, T(Y[idx]), T(M[idx])

    # самопроверка: torch-сеть и её numpy-копия (то, что пойдёт в predict.py) считают одно и то же
    chk = np.sort(use[:min(256, N)])
    with torch.no_grad():
        z1, z2, f, _, _ = make_batch(chk)
        pt = net(z1, z2, f).double().cpu().numpy()
    sn = snapshot()
    pn = sn._forward(z1.double().cpu().numpy(), z2.double().cpu().numpy(), f.double().cpu().numpy())
    k0 = int(K[chk[0]])
    same = chk[K[chk] == k0]
    w1n, w2n = Wa[same].astype(np.float64), Wb[same].astype(np.float64)
    z1n, z2n, _ = sn._inputs(np.zeros((len(same), F)), k0, w1n, w2n)
    z1t, z2t, _, _, _ = make_batch(same)
    err_net = float(np.abs(pt - pn).max())
    err_in = max(float(np.abs(z1t.double().cpu().numpy() - z1n).max()),
                 float(np.abs(z2t.double().cpu().numpy() - z2n).max()))
    log(f"     самопроверка torch = numpy: сеть {err_net:.1e}, входы {err_in:.1e}")
    if not (err_net < 1e-4 and err_in < 1e-3):
        raise SystemExit("lob: numpy-копия сети считает не то же, что torch — обучение остановлено")

    best, best_net, bad, cur_lr = -np.inf, snapshot(), 0, lr
    steps = max(1, N // batch)
    for ep in range(epochs):
        net.train()
        perm = use[rng.permutation(N)]
        tot, cnt = 0.0, 0.0
        for s in range(steps):
            idx = np.sort(perm[s * batch:(s + 1) * batch])
            z1, z2, f, y, m = make_batch(idx)
            r = (net(z1, z2, f) - y) * m
            a = r.abs()
            loss_sum = torch.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta)).sum()
            denom = m.sum().clamp_min(1.0)
            opt.zero_grad()
            (loss_sum / denom).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss_sum.item(); cnt += denom.item()
        snap = snapshot()
        score = es(snap) if es is not None else float(ep)
        log(f"     эпоха {ep + 1}: лосс {tot / max(cnt, 1):.4f}, корреляция на днях остановки {score:.4f}, lr {cur_lr:.1e}")
        if score > best + 1e-5:
            best, best_net, bad = score, snap, 0
        else:
            bad += 1
            cur_lr *= 0.5
            for g in opt.param_groups:
                g["lr"] = cur_lr
            if bad >= patience:
                break
    return best_net, best


# ==================================================================== строки дней (для experiment.py)
# experiment.py передаёт моделям только матрицу признаков X; номер строки сетки, день и инструмент
# этой матрицы запоминаются здесь (по самому объекту X, не по id: объект хранится в записи).
REG = {}
DAYWIN = {}         # (инструмент, день) → (строки, w1, w2) — окна дней трейна, уже загруженные
DATA_DIR = None


def register(X, inst, date, rows):
    REG[id(X)] = (X, inst, date, np.asarray(rows, np.int64))


def unregister(X):
    REG.pop(id(X), None)


def lookup(X):
    e = REG.get(id(X))
    if e is None or e[0] is not X:
        raise RuntimeError("lob: у матрицы признаков нет записи о строках дня (ошибка в experiment.py)")
    return e[1:]


def clear():
    REG.clear()
    DAYWIN.clear()


def predict_registered(net, X, k):
    """Прогноз для матрицы признаков дня, зарегистрированной в REG. → (n, 3)."""
    inst, date, rows = lookup(X)
    d = DAYWIN.get((inst, date))
    if d is not None and len(d[0]) == len(rows) and np.array_equal(d[0], rows):
        return net.predict_windows(X, k, d[1], d[2])
    if DATA_DIR is None:
        raise RuntimeError("lob: не задана папка данных")
    L1, BK = raw_day(DATA_DIR, inst, date)
    return net.predict_raw(X, k, L1, BK, rows)
