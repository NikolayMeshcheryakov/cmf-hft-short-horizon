"""GRU v3 без torch: прогноз в numpy для predict.py (сдача) и перевод весов torch → npz.

Сеть та же, что в gru2.make_net: вход (признаки, нормированные как при обучении, + one-hot инструмента)
→ Linear H (ReLU) → GRU H × L → Linear → 3 горизонта; плюс обход Linear вход → 3. Состояние с начала дня
до конца (в начале дня — ноль). Несколько сидов — прогнозы усредняются.

Причинность: строка t зависит только от входов строк ≤ t (рекуррентность слева направо). Входные проекции
считаются кусками фиксированной длины (последний кусок дополняется нулями), поэтому форма каждой операции не
зависит от длины дня — результат для строк ≤ T побитово один и тот же при любой обрезке данных.

Формулы GRU (как в torch.nn.GRU, порядок блоков r, z, n):
  r = σ(W_ir x + b_ir + W_hr h + b_hr);  z = σ(W_iz x + b_iz + W_hz h + b_hz)
  n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn));  h' = (1 − z) ⊙ n + z ⊙ h
"""
import numpy as np

from common import HORIZONS, TARGET_INSTRUMENTS

Z_CLIP = 8.0          # как gru2.Z_CLIP
CHUNK = 4096          # строк в одном куске входных проекций (фиксировано — см. причинность)


def normalize(X, st):
    """Как gru2.normalize: обрезка по квантилям трейна, стандартизация, ±8, float16."""
    X = np.clip(X.astype(np.float64), st["lo"], st["hi"])
    X = (X - st["mu"]) / st["sd"]
    return np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -Z_CLIP, Z_CLIP).astype(np.float16)


def _sigmoid(x, out):
    np.negative(x, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.reciprocal(out, out=out)
    return out


class GRU3Numpy:
    def __init__(self, seeds, norm, feats, layers, hidden):
        self.seeds = seeds            # список словарей весов float32 (по сидам)
        self.norm = norm              # {инструмент: {lo, hi, mu, sd}}
        self.feats = list(feats)
        self.layers = layers
        self.hidden = hidden

    # ---------------------------------------------------------------- файлы
    @staticmethod
    def from_state_dicts(state_dicts, norm, feats):
        """state_dicts — список state_dict() сетей torch (по сидам) → GRU3Numpy."""
        seeds = []
        for sd in state_dicts:
            w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}
            seeds.append(w)
        layers = sum(1 for k in seeds[0] if k.startswith("gru.weight_ih_l"))
        hidden = seeds[0]["inp.weight"].shape[0]
        return GRU3Numpy(seeds, norm, feats, layers, hidden)

    def save(self, path):
        out = {"feats": np.array(self.feats), "n_seeds": np.array(len(self.seeds)),
               "layers": np.array(self.layers), "hidden": np.array(self.hidden)}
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
        return GRU3Numpy(seeds, norm, [str(f) for f in z["feats"]], int(z["layers"]), int(z["hidden"]))

    # ---------------------------------------------------------------- прогноз
    def predict(self, Xs):
        """Xs: {инструмент: X (T, F) — признаки self.feats в исходных единицах}. → {инструмент: (T, 3)}.
        Все инструменты считаются одним батчем (одни и те же веса, разный one-hot)."""
        insts = [i for i in TARGET_INSTRUMENTS if i in Xs]
        if not insts:
            return {}
        T = len(Xs[insts[0]])
        B, H = len(insts), self.hidden
        A = np.zeros((B, T, len(self.feats) + len(TARGET_INSTRUMENTS)), np.float32)
        for b, i in enumerate(insts):
            A[b, :, :len(self.feats)] = normalize(Xs[i], self.norm[i]).astype(np.float32)
            A[b, :, len(self.feats) + TARGET_INSTRUMENTS.index(i)] = 1.0
        out = np.zeros((B, T, 3), np.float64)
        for w in self.seeds:
            out += self._run(A, w)
        out /= len(self.seeds)
        return {i: out[b] for b, i in enumerate(insts)}

    def _run(self, A, w):
        B, T, nin = A.shape
        H, L = self.hidden, self.layers
        WinT, binp = np.ascontiguousarray(w["inp.weight"].T), w["inp.bias"]
        WihT = [np.ascontiguousarray(w[f"gru.weight_ih_l{l}"].T) for l in range(L)]
        WhhT = [np.ascontiguousarray(w[f"gru.weight_hh_l{l}"].T) for l in range(L)]
        bih = [w[f"gru.bias_ih_l{l}"] for l in range(L)]
        bhh = [w[f"gru.bias_hh_l{l}"] for l in range(L)]
        WheadT, bhead = np.ascontiguousarray(w["head.weight"].T), w["head.bias"]
        WskipT, bskip = np.ascontiguousarray(w["skip.weight"].T), w["skip.bias"]
        h = [np.zeros((B, H), np.float32) for _ in range(L)]
        res = np.empty((B, T, 3), np.float32)
        gh = np.empty((B, 3 * H), np.float32)
        r = np.empty((B, H), np.float32)
        zg = np.empty((B, H), np.float32)
        n = np.empty((B, H), np.float32)
        tmp = np.empty((B, H), np.float32)
        for c0 in range(0, T, CHUNK):
            c1 = min(T, c0 + CHUNK)
            Ac = np.zeros((B, CHUNK, nin), np.float32)            # фиксированная форма куска
            Ac[:, :c1 - c0] = A[:, c0:c1]
            x = np.maximum(Ac.reshape(B * CHUNK, nin) @ WinT + binp, 0.0).astype(np.float32)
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
                    # h = n + z ⊙ (h − n)
                    np.subtract(hl, n, out=tmp)
                    tmp *= zg
                    np.add(n, tmp, out=hl)
                    O[:, t] = hl
                O[:, c1 - c0:] = 0.0
                x = O.reshape(B * CHUNK, H)
            y = (x @ WheadT + bhead) + (Ac.reshape(B * CHUNK, nin) @ WskipT + bskip)
            res[:, c0:c1] = y.reshape(B, CHUNK, 3)[:, :c1 - c0]
        return res.astype(np.float64)


def horizons_of(P):
    return {h: P[:, j] for j, h in enumerate(HORIZONS)}
