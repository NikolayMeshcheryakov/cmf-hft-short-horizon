"""Network combining GRU, TCN and slow LSTM branches for multi-time-scale modeling.
The GRU captures long-term dependencies while the TCN captures short-term patterns via dilated convolutions.
The slow LSTM processes exponentially smoothed inputs to capture very long-term trends.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

    class TCNBranch(nn.Module):
        """Temporal Convolutional Network branch with dilated convolutions."""
        
        def __init__(self, input_size, hidden_size, kernel_size=3, dilation=2):
            super().__init__()
            self.kernel_size = kernel_size
            self.dilation = dilation
            self.padding = (kernel_size - 1) * dilation
            
            # Single dilated convolution layer
            self.conv = nn.Conv1d(input_size, hidden_size, kernel_size, 
                                padding=0, dilation=dilation)
            nn.init.kaiming_normal_(self.conv.weight)
            
            # Output projection
            self.proj = nn.Linear(hidden_size, hidden_size)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            
        def forward(self, x, prev_inputs=None):
            """
            x: (S, L, input_size)
            prev_inputs: (S, padding, input_size) or None
            """
            S, L, _ = x.shape
            
            # Prepare input with previous context if available
            if prev_inputs is not None:
                x_padded = torch.cat([prev_inputs, x], dim=1)  # (S, padding+L, input_size)
            else:
                x_padded = F.pad(x, (0, 0, self.padding, 0))  # Pad with zeros at beginning
            
            # Transpose for Conv1d: (S, input_size, padding+L)
            x_conv = x_padded.transpose(1, 2)
            
            # Apply causal dilated convolution
            conv_out = self.conv(x_conv)  # (S, hidden_size, L)
            
            # Transpose back: (S, L, hidden_size)
            out = conv_out.transpose(1, 2)
            
            # Apply projection
            out = self.proj(out)
            
            # Update previous inputs for next chunk
            new_prev_inputs = x_padded[:, -self.padding:, :] if self.padding > 0 else torch.empty(S, 0, x.shape[2], device=x.device)
            
            return out, new_prev_inputs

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
            
            # Input projections for branches
            self.inp_gru = nn.Linear(nin, hidden)
            self.inp_tcn = nn.Linear(nin, hidden)
            self.inp_slow = nn.Linear(nin, hidden)
            
            # GRU branch
            self.grus = nn.ModuleList([nn.GRU(hidden, hidden, batch_first=True) for _ in range(layers)])
            
            # TCN branch
            self.tcn = TCNBranch(hidden, hidden, kernel_size=3, dilation=2)
            
            # Slow LSTM branch - processes exponentially smoothed inputs
            self.slow_lstm = nn.LSTM(hidden, hidden, batch_first=True)
            
            # Combination layer
            self.combine = nn.Linear(3 * hidden, hidden)
            nn.init.eye_(self.combine.weight[:hidden, :hidden])
            nn.init.eye_(self.combine.weight[hidden:2*hidden, :hidden])
            nn.init.eye_(self.combine.weight[2*hidden:, :hidden])
            nn.init.zeros_(self.combine.bias)
            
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
                
            # Process input for all branches
            z_gru_input = torch.relu(self.inp_gru(zin))
            z_tcn_input = torch.relu(self.inp_tcn(zin))
            z_slow_input = torch.relu(self.inp_slow(zin))
            
            # Extract previous states if available
            if hs is not None and len(hs) >= layers + 4:
                gru_hs = hs[:layers]  # GRU hidden states
                tcn_prev = hs[layers]  # Previous inputs for TCN
                slow_h = hs[layers + 1]  # Hidden state for slow LSTM
                slow_c = hs[layers + 2]  # Cell state for slow LSTM
                slow_ema = hs[layers + 3]  # Previous EMA value for slow branch
            else:
                gru_hs = [None] * layers
                tcn_prev = None
                slow_h = None
                slow_c = None
                slow_ema = None
            
            # GRU branch
            z_gru = z_gru_input
            new_gru_hs = []
            for i, g in enumerate(self.grus):
                z_gru, h = g(z_gru, gru_hs[i])
                new_gru_hs.append(h)
                if i in self.after:
                    z_gru = self.cross[str(i)](z_gru, pres)
            
            # TCN branch
            z_tcn, new_tcn_prev = self.tcn(z_tcn_input, tcn_prev)
            
            # Slow LSTM branch - causal exponential smoothing
            alpha = 0.125  # Smoothing factor for EMA (tau = 8 steps)
            S, L, H = z_slow_input.shape
            
            # Initialize EMA state if not provided
            if slow_ema is None:
                ema_state = torch.zeros(S, H, device=z_slow_input.device)
            else:
                ema_state = slow_ema.clone()
                
            # Compute exponentially smoothed inputs causally
            ema_inputs = []
            for t in range(L):
                inp_t = z_slow_input[:, t, :]  # (S, H)
                ema_state = alpha * inp_t + (1 - alpha) * ema_state  # Causal update
                ema_inputs.append(ema_state)
            ema_seq = torch.stack(ema_inputs, dim=1)  # (S, L, H)
            
            # Prepare initial LSTM state
            if slow_h is not None and slow_c is not None:
                slow_hs = (slow_h, slow_c)
            else:
                slow_hs = None
            
            # Pass through slow LSTM
            z_slow, new_slow_hs = self.slow_lstm(ema_seq, slow_hs)
            
            # Combine branches
            z_combined = torch.cat([z_gru, z_tcn, z_slow], dim=-1)
            z_final = torch.relu(self.combine(z_combined))
            
            # Prepare new hidden states - all as tensors in a flat list
            new_hs = new_gru_hs + [new_tcn_prev, new_slow_hs[0], new_slow_hs[1], ema_state]
            
            return self.head(z_final) + self.skip(xo), new_hs

    return Net()
