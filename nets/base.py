"""Base network for autoresearch: a copy of make_net4 from gru4.py with the gru4o6 settings (best single network).
Input = [piecewise-linear encoding of features | raw features | instrument one-hot] -> Linear -> GRU (layers x hidden)
-> attention between the 4 instruments of the same day at the same step -> head (3 horizons) + linear skip from input.
"""
import numpy as np
import torch
import torch.nn as nn

NI = 4      # streams of one day: BTC, ETH, SOL, PEPE

HP = {"lr": 4e-4, "hidden": 128}


def make_net(nfeat, hidden, layers, cross="attn", cross_pos="end", heads=4, edges=None):
    """nfeat — number of features (without one-hot). edges — (nfeat, bins+1) bin edges or None."""
    class Cross(nn.Module):
        """Mixes the states of the 4 instruments of one day at the same step. o: (D*4, L, H), streams go day by day."""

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
            """x (S, L, F) float32, oh (S, 1, 4), pres (S/4, 4) bool; hs — list of layer states (None at day start)."""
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
