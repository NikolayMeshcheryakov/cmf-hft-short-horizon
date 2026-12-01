"""GRU v4 без torch: прогноз в numpy для predict.py (сдача) и перевод весов torch → npz.

Сеть та же, что в gru4.make_net4:
  вход = признаки (нормированные как при обучении, float16 → float32) + one-hot инструмента;
  кусочно-линейное кодирование (если ple_bins > 0): clip((x − lo) / wd, 0, 1) по корзинам каждого признака;
  → Linear H (ReLU) → GRU H × L (каждый слой — отдельный nn.GRU) → смешивание 4 активов одного момента
  (внимание или среднее) после слоёв из «after» → Linear → 3 горизонта; плюс обход Linear (сырые признаки
  + one-hot) → 3. Состояние с начала дня до конца (в начале дня — ноль). Несколько сидов — прогнозы усредняются.

Причинность: строка t зависит только от входов строк ≤ t: рекуррентность слева направо, а смешивание активов
идёт внутри ОДНОГО момента t (вперёд не смотрит). Входные проекции считаются кусками фиксированной длины
(последний кусок дополняется нулями), поэтому форма каждой операции не зависит от длины дня.

Формулы GRU (как в torch.nn.GRU, порядок блоков r, z, n):
  r = σ(W_ir x + b_ir + W_hr h + b_hr);  z = σ(W_iz x + b_iz + W_hz h + b_hz)
  n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn));  h' = (1 − z) ⊙ n + z ⊙ h
Внимание (как nn.MultiheadAttention, q = k = v = LayerNorm(состояния 4 активов)):
  Q, K, V = LN·W_qᵀ + b_q, …;  по головам: softmax(Q Kᵀ / √d) V;  выход ·W_oᵀ + b_o;  состояние += выход.
"""
import json

import numpy as np

from common import HORIZONS, TARGET_INSTRUMENTS
from gru3np import _sigmoid, normalize

NI = len(TARGET_INSTRUMENTS)
CHUNK = 2048          # строк в одном куске (фиксировано — см. причинность); меньше, чем у gru3: вход с корзинами шире


class GRU4Numpy:
    def __init__(self, seeds, norm, feats, arch):
        self.seeds = seeds            # список словарей весов float32 (по сидам)
        self.norm = norm              # {инструмент: {lo, hi, mu, sd}}
        self.feats = list(feats)
        self.arch = dict(arch)        # hidden, layers, cross, cross_pos, heads, ple_bins
        self.hidden = int(arch["hidden"])
        self.layers = int(arch["layers"])
        after = set()
        if arch["cross"] != "none":
            if arch["cross_pos"] in ("end", "both"):
                after.add(self.layers - 1)
            if arch["cross_pos"] in ("mid", "both") and self.layers > 1:
                after.add(0)
        self.after = sorted(after)

    # ---------------------------------------------------------------- файлы
    @staticmethod
    def from_state_dicts(state_dicts, norm, feats, arch):
        """state_dicts — список state_dict() сетей torch (по сидам) → GRU4Numpy."""
        seeds = []
        for sd in state_dicts:
            seeds.append({k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()})
        return GRU4Numpy(seeds, norm, feats, arch)

    def save(self, path):
        out = {"feats": np.array(self.feats), "n_seeds": np.array(len(self.seeds)),
               "arch": np.array(json.dumps(self.arch))}
        for s, w in enumerate(self.seeds):
            for k, v in w.items():
                out[f"s{s}|{k}"] = v
        for i, st in self.norm.items():
            for k in ("lo", "hi", "mu", "sd"):
                out[f"norm|{i}|{k}"] = np.asarray(st[k], np.float64)
        with open(path, "wb") as f:
            np.savez(f, **out)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        ns = int(z["n_seeds"])
        seeds = [{} for _ in range(ns)]
        norm = {}
        for k in z.files:
            if k.startswith("s") and "|" in k:
                s, name = k.split("|", 1)
                seeds[int(s[1:])][name] = z[k].astype(np.float32)
            elif k.startswith("norm|"):
                _, i, nm = k.split("|")
                norm.setdefault(i, {})[nm] = z[k]
        return GRU4Numpy(seeds, norm, [str(f) for f in z["feats"]], json.loads(str(z["arch"])))

    # ---------------------------------------------------------------- прогноз
    def predict(self, Xs):
        """Xs: {инструмент: X (T, F) — признаки self.feats в исходных единицах}. → {инструмент: (T, 3)}.
        Все 4 инструмента дня идут одной группой (как при обучении); инструмента нет — нули и маска
        во внимании, прогноз для него не возвращается."""
        insts = [i for i in TARGET_INSTRUMENTS if i in Xs]
        if not insts:
            return {}
        T = len(Xs[insts[0]])
        F = len(self.feats)
        A = np.zeros((NI, T, F), np.float32)
        pres = np.zeros(NI, bool)
        for q, i in enumerate(TARGET_INSTRUMENTS):
            if i in Xs:
                A[q] = normalize(Xs[i], self.norm[i]).astype(np.float32)
                pres[q] = True
        out = np.zeros((NI, T, 3), np.float64)
        for w in self.seeds:
            out += self._run(A, pres, w)
        out /= len(self.seeds)
        return {i: out[TARGET_INSTRUMENTS.index(i)] for i in insts}

    def _cross(self, O, pres, w, l):
        """O (4, C, H) — состояния 4 активов; смешивание внутри каждого момента. → (4, C, H)."""
        p = f"cross.{l}."
        if self.arch["cross"] == "attn":
            H, nh = self.hidden, int(self.arch["heads"])
            hd = H // nh
            t = O.transpose(1, 0, 2)                                      # (C, 4, H)
            mu = t.mean(-1, keepdims=True)
            var = ((t - mu) ** 2).mean(-1, keepdims=True)
            q = ((t - mu) / np.sqrt(var + 1e-5) * w[p + "norm.weight"] + w[p + "norm.bias"]).astype(np.float32)
            W, b = w[p + "att.in_proj_weight"], w[p + "att.in_proj_bias"]
            C = t.shape[0]
            Q = (q @ W[:H].T + b[:H]).reshape(C, NI, nh, hd)
            K = (q @ W[H:2 * H].T + b[H:2 * H]).reshape(C, NI, nh, hd)
            V = (q @ W[2 * H:].T + b[2 * H:]).reshape(C, NI, nh, hd)
            s = np.einsum("cihd,cjhd->chij", Q, K) / np.float32(np.sqrt(hd))
            if not pres.all():
                s[:, :, :, ~pres] = -np.inf
            s -= s.max(-1, keepdims=True)
            np.exp(s, out=s)
            s /= s.sum(-1, keepdims=True)
            a = np.einsum("chij,cjhd->cihd", s, V).reshape(C, NI, H)
            upd = (a @ w[p + "att.out_proj.weight"].T + w[p + "att.out_proj.bias"]).transpose(1, 0, 2)
        else:                                                             # mean: среднее трёх соседей
            pw = pres.astype(np.float32)[:, None, None]
            tot = (O * pw).sum(0, keepdims=True)
            cnt = pw.sum(0, keepdims=True)
            others = (tot - O * pw) / np.maximum(cnt - pw, 1.0)
            hid = np.maximum(np.concatenate([O, others], -1) @ w[p + "lin.weight"].T + w[p + "lin.bias"], 0.0)
            upd = hid @ w[p + "out.weight"].T + w[p + "out.bias"]
        return (O + upd).astype(np.float32)

    def _run(self, A, pres, w):
        B, T, F = A.shape
        H, L = self.hidden, self.layers
        ple = "lo" in w
        Win, binp = w["inp.weight"], w["inp.bias"]
        if ple:
            lo, wd = w["lo"], w["wd"]                                     # (F, bins)
            nb = lo.shape[1]
            WeT = np.ascontiguousarray(Win[:, :F * nb].T)                 # корзины (порядок f, корзина)
            WxT = np.ascontiguousarray(Win[:, F * nb:].T)                 # сырые признаки + one-hot
        else:
            WxT = np.ascontiguousarray(Win.T)
        WihT = [np.ascontiguousarray(w[f"grus.{l}.weight_ih_l0"].T) for l in range(L)]
        WhhT = [np.ascontiguousarray(w[f"grus.{l}.weight_hh_l0"].T) for l in range(L)]
        bih = [w[f"grus.{l}.bias_ih_l0"] for l in range(L)]
        bhh = [w[f"grus.{l}.bias_hh_l0"] for l in range(L)]
        WheadT, bhead = np.ascontiguousarray(w["head.weight"].T), w["head.bias"]
        WskipT, bskip = np.ascontiguousarray(w["skip.weight"].T), w["skip.bias"]
        oh = np.eye(NI, dtype=np.float32)
        h = [np.zeros((B, H), np.float32) for _ in range(L)]
        res = np.empty((B, T, 3), np.float32)
        gh = np.empty((B, 3 * H), np.float32)
        r = np.empty((B, H), np.float32)
        zg = np.empty((B, H), np.float32)
        n = np.empty((B, H), np.float32)
        tmp = np.empty((B, H), np.float32)
        for c0 in range(0, T, CHUNK):
            c1 = min(T, c0 + CHUNK)
            Xc = np.zeros((B, CHUNK, F), np.float32)                     # фиксированная форма куска
            Xc[:, :c1 - c0] = A[:, c0:c1]
            xo = np.concatenate([Xc, np.broadcast_to(oh[:, None, :], (B, CHUNK, NI))], 2).reshape(B * CHUNK, F + NI)
            pre = xo @ WxT + binp
            if ple:
                e = Xc.reshape(B * CHUNK, F)[:, :, None] - lo
                e /= wd
                np.clip(e, 0.0, 1.0, out=e)
                pre += e.reshape(B * CHUNK, F * nb) @ WeT
                del e
            x = np.maximum(pre, 0.0).astype(np.float32)
            for l in range(L):
                GI = (x @ WihT[l] + bih[l]).astype(np.float32).reshape(B, CHUNK, 3 * H)
                O = np.empty((B, CHUNK, H), np.float32)
                hl = h[l]
                Whh, bh = WhhT[l], bhh[l]
                for t in range(c1 - c0):
                    np.matmul(hl, Whh, out=gh)
                    gh += bh
                    g = GI[:, t]
                    np.add(g[:, :H], gh[:, :H], out=tmp)
                    _sigmoid(tmp, r)
                    np.add(g[:, H:2 * H], gh[:, H:2 * H], out=tmp)
                    _sigmoid(tmp, zg)
                    np.multiply(r, gh[:, 2 * H:], out=n)
                    n += g[:, 2 * H:]
                    np.tanh(n, out=n)
                    np.subtract(hl, n, out=tmp)                           # h = n + z ⊙ (h − n)
                    tmp *= zg
                    np.add(n, tmp, out=hl)
                    O[:, t] = hl
                O[:, c1 - c0:] = 0.0
                if l in self.after:
                    O = self._cross(O, pres, w, l)
                x = O.reshape(B * CHUNK, H)
            y = (x @ WheadT + bhead) + (xo @ WskipT + bskip)
            res[:, c0:c1] = y.reshape(B, CHUNK, 3)[:, :c1 - c0]
        return res.astype(np.float64)


def horizons_of(P):
    return {h: P[:, j] for j, h in enumerate(HORIZONS)}
