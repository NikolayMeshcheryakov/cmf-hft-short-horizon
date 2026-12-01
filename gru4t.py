"""GRU v4 на torch для predict.py (29.11) — для сетей, которых нет в numpy-версии gru4np.py:
сети ИИ-агента (файл сети, gru4tcn / gru4lstm / gru4tfm …) и gru4v7 (два блока признаков).

Модель (models/fin21_<тег>/, пишет gru4.export_model_torch):
  net.py     — текст сети: make_net(nfeat, hidden, layers, cross, cross_pos, heads, edges); отпечаток sha1 сверяется
  gru4t.pt   — веса сетей по сидам (прогнозы сидов усредняются)
  gru4t.npz  — нормировка (основной блок и, если есть, второй), границы корзин кодирования, списки признаков
Вход и порядок вычислений — как при обучении (gru4.predict_days): признаки → нормировка как на диске (обрезка,
стандартизация, ±8, float16) → сеть кусками по CHUNK строк с переносом состояния; 4 инструмента дня — одна группа.

Считаем на CPU (как у организаторов; GRU4T_DEVICE=cuda — на видеокарте). Форма каждого куска не зависит от данных,
каждая строка t зависит только от строк ≤ t (это проверяли check_net.py у агента и causality_check.py для пакета),
поэтому обрезка дня в момент T не меняет прогнозы до T ни на бит.
"""
import hashlib
import importlib.util
import os

import numpy as np

from common import TARGET_INSTRUMENTS
from gru3np import normalize

NI = len(TARGET_INSTRUMENTS)
CHUNK = 4000          # строк в куске (как gru4.predict_days при одном дне)


class GRU4Torch:
    def __init__(self, nets, norm, norm2, n_main, dev):
        self.nets, self.norm, self.norm2, self.n_main, self.dev = nets, norm, norm2, n_main, dev

    @staticmethod
    def load(model_dir, meta):
        import torch
        dev = torch.device(os.environ.get("GRU4T_DEVICE", "cpu"))
        z = np.load(os.path.join(model_dir, meta["norm_file"]), allow_pickle=False)
        feats = [str(f) for f in z["feats"]]
        feats2 = [str(f) for f in z["feats2"]]
        if feats + feats2 != list(meta["features"]):
            raise SystemExit(f"{model_dir}: признаки в gru4t.npz и model.json не совпадают")
        edges = z["edges"] if z["edges"].size else None
        norm = {i: {k: z[f"norm|{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
        norm2 = ({i: {k: z[f"norm2|{i}|{k}"] for k in ("lo", "hi", "mu", "sd")} for i in TARGET_INSTRUMENTS}
                 if feats2 else None)
        path = os.path.join(model_dir, meta["net_file"])
        with open(path, "rb") as f:
            sha = hashlib.sha1(f.read()).hexdigest()[:12]
        if sha != meta["net_sha"]:
            raise SystemExit(f"{path}: файл сети изменён ({sha} ≠ {meta['net_sha']})")
        spec = importlib.util.spec_from_file_location(f"gru4t_net_{sha}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        blob = torch.load(os.path.join(model_dir, meta["file"]), map_location="cpu")
        nets = []
        for sd in blob["seeds"]:
            net = mod.make_net(len(feats) + len(feats2), int(meta["hidden"]), int(meta["layers"]), meta["cross"],
                               meta["cross_pos"], int(meta["heads"]), edges)
            net.load_state_dict(sd)
            nets.append(net.to(dev).eval())
        return GRU4Torch(nets, norm, norm2, len(feats), dev)

    def predict(self, Xs):
        """Xs: {инструмент: X (T, F) — признаки model["features"] в исходных единицах}. → {инструмент: (T, 3)}.
        Инструмента нет — нули и маска во внимании между активами; прогноз для него не возвращается."""
        import torch
        insts = [i for i in TARGET_INSTRUMENTS if i in Xs]
        if not insts:
            return {}
        T, F = Xs[insts[0]].shape
        A = np.zeros((NI, T, F), np.float16)
        pres = np.zeros((1, NI), bool)
        for q, i in enumerate(TARGET_INSTRUMENTS):
            if i in Xs:
                X = Xs[i]
                parts = [normalize(X[:, :self.n_main], self.norm[i])]
                if self.norm2 is not None:
                    parts.append(normalize(X[:, self.n_main:], self.norm2[i]))
                A[q] = np.hstack(parts)
                pres[0, q] = True
        oh = torch.eye(NI)[:, None, :].to(self.dev)
        pr = torch.from_numpy(pres).to(self.dev)
        out = np.zeros((NI, T, 3), np.float64)
        with torch.no_grad():
            for net in self.nets:
                hs = None
                for s0 in range(0, T, CHUNK):
                    xb = torch.from_numpy(np.ascontiguousarray(A[:, s0:s0 + CHUNK])).to(self.dev).float()
                    p, hs = net(xb, oh, pr, hs)
                    out[:, s0:s0 + CHUNK] += p.double().cpu().numpy()
        out /= len(self.nets)
        return {i: out[TARGET_INSTRUMENTS.index(i)] for i in insts}
