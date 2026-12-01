"""Блок признаков v6 — 12 признаков, которые построил AI-агент (agent_loop.py + feature_lab.py) и которые
подтвердились на днях валидации (feature_lab.py confirm: причинность обрезкой дня, не дубль наших признаков,
значимы сверх прогноза ансамбля на ≥ 2 монетах). Код признаков — дословно из D:\\hft\\agent\\confirmed.

Признаки считаются тем же контекстом ctx, что и на стенде агента: сетка 100 мс одного дня (индекс 0 = 00:00 UTC),
котировки, сделки и стакан берутся теми же функциями (quotes_raw_two_days / trades_full_two_days / book_depth)
и так же приводятся к float32 — значения совпадают со стендом. Код выполняется в песочнице feature_lab.load_feature.
На сетку 500 мс берётся бар 5·r (как в features.py). NaN → 0.
"""
import numpy as np

from common import TARGET_INSTRUMENTS
from features import BARS_PER_DAY, STEP, book_depth
from features_v2 import trades_full_two_days
from features_v3 import quotes_raw_two_days
import feature_lab as FL

CODES = {
    'best_quote_refill_asym_ewm8_2': "def feature(ctx):\n    # volume change on best bid and ask over the last bar (100\u202fms)\n    bid_vol = ctx.bidq('self')\n    ask_vol = ctx.askq('self')\n\n    # change since previous bar (causal because we use lag)\n    d_bid = bid_vol - ctx.lag(bid_vol, 1)\n    d_ask = ask_vol - ctx.lag(ask_vol, 1)\n\n    # only keep positive refills (ignore depletions)\n    refill_bid = np.where(d_bid > 0, d_bid, 0.0)\n    refill_ask = np.where(d_ask > 0, d_ask, 0.0)\n\n    # asymmetry = (refill_bid - refill_ask) / (refill_bid + refill_ask + eps)\n    eps = 1e-12\n    asym = ctx.safe_div(refill_bid - refill_ask,\n                        refill_bid + refill_ask + eps)\n\n    # smooth with a relatively long ewm (≈ 0.8\u202fs) to capture the prevailing bias\n    return ctx.ewm(asym, halflife=8)\n",
    'bid_ask_update_ewm_diff': "def feature(ctx):\n    # which market are we analysing?\n    m = 'self'\n\n    # flag = 1 when bid price OR bid quantity changed compared to previous bar\n    bid_change = (ctx.lag(ctx.bid(m), 1) != ctx.bid(m)).astype(float) + \\\n                 (ctx.lag(ctx.bidq(m), 1) != ctx.bidq(m)).astype(float)\n\n    # same for ask side\n    ask_change = (ctx.lag(ctx.ask(m), 1) != ctx.ask(m)).astype(float) + \\\n                 (ctx.lag(ctx.askq(m), 1) != ctx.askq(m)).astype(float)\n\n    # recent (causal) counts of changes – exponential weighting (halflife ≈ 1\u202fs → 10 bars)\n    bid_ewm = ctx.ewm(bid_change, halflife=10)\n    ask_ewm = ctx.ewm(ask_change, halflife=10)\n\n    # difference, normalised to keep scale stable\n    diff = bid_ewm - ask_ewm\n    scale = ctx.safe_div(bid_ewm + ask_ewm, 1.0)   # avoid division by zero\n    return diff / scale\n",
    'book_depth_flow_imbalance_velocity': "def feature(ctx):\n    b = ctx.book('bid')\n    a = ctx.book('ask')\n    if b is None or a is None:\n        return np.zeros(ctx.n, dtype=np.float64)\n\n    # Buckets 1 to 3 correspond to depth around 1-2 bp\n    b_depth = b[:, 1:4].sum(axis=1)\n    a_depth = a[:, 1:4].sum(axis=1)\n\n    tot = b_depth + a_depth\n    imb_1_2bp = ctx.safe_div(b_depth - a_depth, tot)\n    imb_1_2bp = np.nan_to_num(imb_1_2bp, 0.0)\n\n    # Acceleration: fast EWM minus slow EWM of depth imbalance\n    fast_imb = ctx.ewm(imb_1_2bp, 2)\n    slow_imb = ctx.ewm(imb_1_2bp, 10)\n    \n    return fast_imb - slow_imb\n",
    'depth_asymmetry_ewm_10': "def feature(ctx):\n    # volumes at the first level (0.5\u202fbp) of the order‑book\n    # book returns an (N × 11) matrix; column 0 corresponds to 0.5\u202fbp\n    bid_vol = ctx.book('bid', None)[:, 0]\n    ask_vol = ctx.book('ask', None)[:, 0]\n\n    # raw asymmetry (bid volume – ask volume)\n    asym = bid_vol - ask_vol\n\n    # exponentially weighted moving average with half‑life ≈ 1\u202fs (10 bars)\n    asym_ewm = ctx.ewm(asym, halflife=10)\n\n    return asym_ewm\n",
    'ewm_abs_ret_10': "def feature(ctx):\n    # log‑mid price series for the perp\n    logmid = ctx.logmid('self')\n    # one‑step log return: Δlogmid_t = logmid_t – logmid_{t‑1}\n    ret = logmid - ctx.lag(logmid, 1)\n\n    # absolute returns (NaN stays NaN)\n    abs_ret = np.abs(ret)\n\n    # exponential moving average with half‑life of 10 bars (1\u202fs)\n    # ctx.ewm returns an array of the same length, causal by construction\n    return ctx.ewm(abs_ret, halflife=10)\n",
    'ewm_imbalance_change_10': "def feature(ctx):\n    # best‑quote imbalance (bid volume – ask volume) / (total volume)\n    bid_q = ctx.bidq('self')\n    ask_q = ctx.askq('self')\n    total = bid_q + ask_q\n    # avoid division by zero → set imbalance to 0 where no depth\n    imb = np.where(total > 0, (bid_q - ask_q) / total, 0.0)\n\n    # absolute change of imbalance (causal)\n    imb_change = np.abs(imb - ctx.lag(imb, 1))\n\n    # EWMA of that change, halflife ≈ 10 bars (1\u202fs)\n    ewm_change = ctx.ewm(imb_change, halflife=10)\n    return ewm_change\n",
    'latent_lead_mid_pressure': "def feature(ctx):\n    target = ctx.target\n    if 'BTC' in target:\n        m = 'usd1' if ctx.has('usd1') else 'spot'\n    elif 'ETH' in target:\n        m = 'usd1' if ctx.has('usd1') else 'spot'\n    elif 'SOL' in target:\n        m = 'eth'\n    elif 'PEPE' in target:\n        m = 'usdc'\n    else:\n        m = 'spot'\n    \n    lead_mid = ctx.mid(m)\n    perp_mid = ctx.mid(None)\n    \n    lead_ret = ctx.safe_div(lead_mid - ctx.lag(lead_mid, 1), ctx.lag(lead_mid, 1))\n    lead_ret = ctx.ffill(lead_ret)\n    \n    perp_stuck = np.abs(perp_mid - ctx.lag(perp_mid, 1)) < 1e-12\n    latent = np.where(perp_stuck, lead_ret, 0.0)\n    signal = ctx.ewm(latent, 4)\n    return np.nan_to_num(signal, 0.0)\n",
    'lead_lag_recon_error': 'def feature(ctx):\n    # Identify lead market\n    lead = None\n    if ctx.has(\'usd1\'):\n        lead = \'usd1\'\n    elif ctx.has(\'usdc\'):\n        lead = \'usdc\'\n    if lead is None:\n        return np.zeros(ctx.n)\n\n    perp_mid = ctx.logmid(None)\n    lead_mid = ctx.logmid(lead)\n    \n    # We want to predict perp_mid(t) using lead_mid(t-3), lead_mid(t-6), lead_mid(t-9).\n    # Let y = perp_mid(t)\n    # Let x1 = lead_mid(t-3), x2 = lead_mid(t-6), x3 = lead_mid(t-9)\n    \n    # We calculate the residual: y - (b0 + b1*x1 + b2*x2 + b3*x3)\n    # To avoid loops and complex solving, we use a fixed simple regression or just\n    # the deviation from a known lag relationship.\n    # Hypothesis: The correlation is high at +100 to +300ms.\n    # Let\'s compute the "unexplained variance" or simply the residual from a 1-lag model\n    # and see if the error pattern predicts future moves.\n    \n    # Simple approach: Residual of perp movement relative to lead movement at lag 3.\n    # perp_ret_1 = perp_mid(t) - perp_mid(t-1)\n    # lead_ret_3 = lead_mid(t) - lead_mid(t-3) -- this is looking at the change that just happened in lead\n    # Actually, lead leads. So perp(t) should relate to lead(t-1), lead(t-2), lead(t-3).\n    \n    # Let\'s compute the residual of the perp price from a weighted sum of past lead prices.\n    # y_t = perp_mid_t\n    # x_1 = lead_mid_{t-1}\n    # x_2 = lead_mid_{t-2}\n    # x_3 = lead_mid_{t-3}\n    \n    # We can\'t do dynamic regression easily without loops.\n    # Instead, we measure the "recon error" of a static 1:1 mapping shifted by 2 bars (200ms).\n    # If perp(t) != lead(t-2) + offset, the difference is new info.\n    \n    # Better: Compute the residual of the perp price from the interpolated lead price.\n    # lead_interp = 0.5*lead(t-1) + 0.5*lead(t-2) (roughly lead(t-1.5))\n    # residual = perp(t) - (alpha * lead_interp + beta)\n    \n    # Since we can\'t estimate alpha/beta causally per bar easily without state,\n    # let\'s use the Z-score of the deviation.\n    \n    l1 = ctx.lag(lead_mid, 1)\n    l2 = ctx.lag(lead_mid, 2)\n    l3 = ctx.lag(lead_mid, 3)\n    \n    # Simple heuristic: The perp should follow the lead. \n    # Deviation = perp_mid - (l1 + l2 + l3)/3 \n    # This measures how far the perp is from the "average recent lead level".\n    \n    lead_avg = (l1 + l2 + l3) / 3.0\n    deviation = perp_mid - lead_avg\n    \n    # Smooth the deviation to get the persistent "gap" error\n    # This is distinct from simple lag returns because it looks at the level deviation\n    # relative to a multi-lag average, capturing the "spring" back or divergence.\n    \n    # Standardize the deviation locally to capture outliers\n    # Use zscore with a fairly long window to capture normal range\n    z_dev = ctx.zscore(deviation, 100)\n    \n    return z_dev\n',
    'lead_logmid_acceleration_shock': "def feature(ctx):\n    target = ctx.target\n    if target.startswith('BTC') or target.startswith('ETH'):\n        lead = 'usd1' if ctx.has('usd1') else None\n    elif target.startswith('SOL'):\n        lead = 'eth' if ctx.has('eth') else None\n    elif 'PEPE' in target:\n        lead = 'usdc' if ctx.has('usdc') else None\n    else:\n        lead = None\n\n    if lead is None or not ctx.has(lead):\n        return np.zeros(ctx.n, dtype=np.float64)\n\n    lm = ctx.logmid(lead)\n    ret1 = lm - ctx.lag(lm, 1)\n    accel = ret1 - ctx.lag(ret1, 1)\n    \n    ret_var = ctx.ewm(ret1 ** 2, 20) - (ctx.ewm(ret1, 20) ** 2)\n    vol = np.sqrt(np.maximum(ret_var, 1e-12))\n    \n    res = ctx.safe_div(accel, vol)\n    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)\n",
    'lead_mid_evaporation_hf': 'def feature(ctx):\n    # Determine the relevant leading market to avoid hardcoding symbols\n    if ctx.has(\'usd1\'):\n        lead_m = \'usd1\'\n    elif ctx.has(\'usdc\'):\n        lead_m = \'usdc\'\n    elif ctx.has(\'spot\'):\n        lead_m = \'spot\'\n    else:\n        return np.zeros(ctx.n)\n        \n    lead_mid = ctx.mid(lead_m)\n    self_mid = ctx.mid(\'self\')\n    \n    # Calculate bps deviation from the leader\n    bps = 1e4\n    gap_bps = ctx.safe_div(lead_mid - self_mid, self_mid) * bps\n    \n    # 1. The average absolute gap (information volume) in the last 0.5s\n    gap_avg = ctx.rmean(np.abs(gap_bps), 5)\n    \n    # 2. The total variation of the gap in the last 0.5s (information churn)\n    gap_diff = np.abs(ctx.lag(gap_bps, 1) - gap_bps)\n    churn = ctx.rsum(gap_diff, 5)\n    \n    # Ratio: if churn is high relative to the absolute gap, the perp is rapidly \n    # "evaporating" the lead, implying the front-running signal is currently active.\n    # High values are best handled via log to prevent division by zero.\n    ratio = ctx.safe_div(churn, gap_avg)\n    return np.log1p(np.abs(ratio))\n',
    'lead_quote_imbalance_momentum': "def feature(ctx):\n    target = ctx.target\n    if 'BTC' in target:\n        m = 'usd1' if ctx.has('usd1') else 'spot'\n    elif 'ETH' in target:\n        m = 'usd1' if ctx.has('usd1') else 'spot'\n    elif 'SOL' in target:\n        m = 'eth'\n    elif 'PEPE' in target:\n        m = 'usdc'\n    else:\n        m = 'spot'\n    \n    bidq = ctx.bidq(m)\n    askq = ctx.askq(m)\n    denom = bidq + askq\n    imb = ctx.safe_div(bidq - askq, denom)\n    imb = ctx.ffill(imb)\n    \n    imb_fast = ctx.ewm(imb, 3)\n    imb_slow = ctx.ewm(imb, 10)\n    accel = imb_fast - imb_slow\n    return np.nan_to_num(accel, 0.0)\n",
    'microstructure_trade_pick_zscore': 'def feature(ctx):\n    # Get trade quantities\n    buy_qty = ctx.trades(\'buy_qty\', \'self\')\n    sell_qty = ctx.trades(\'sell_qty\', \'self\')\n    \n    # Calculate net trade flow\n    net_flow = buy_qty - sell_qty\n    \n    # Get spread in bps\n    spread_bps = ctx.spread_bps(\'self\')\n    \n    # Normalize net flow by spread to get a "pick" intensity\n    # A high spread means less aggressive flow per unit volume is expected.\n    pick_intensity = ctx.safe_div(net_flow, spread_bps + 0.1)\n    \n    # Calculate rolling z-score of this intensity over 100 bars (10 sec)\n    # This normalizes for the local level of activity.\n    zscore = ctx.zscore(pick_intensity, 100)\n    \n    return np.nan_to_num(zscore, nan=0.0, posinf=0.0, neginf=0.0)\n',
}
V6_NAMES = ["ag_" + k for k in CODES]
_FUNCS = {}


def _funcs():
    if not _FUNCS:
        for k, code in CODES.items():
            _FUNCS[k] = FL.load_feature(code)
    return _FUNCS


class MemCtx(FL.Ctx):
    """Тот же ctx, что на стенде агента, но данные берутся из сырых файлов (а не из папки стенда), лениво."""

    def __init__(self, root, day, target, qcache):
        super().__init__("", day, target)
        self._root, self._day, self._q, self._mem = root, day, qcache, {}

    def _load(self, name):
        if name in self._mem:
            return self._mem[name]
        d = {}
        if name in FL.MARKETS:
            b, a, bq, aq, fr = (x[BARS_PER_DAY:] for x in quotes_raw_two_days(self._root, name, self._day, self._q))
            for fld, x in (("bid", b), ("ask", a), ("bq", bq), ("aq", aq)):
                d[fld] = np.asarray(x, np.float32)
            d["fresh"] = np.asarray(fr, bool)
        if name in FL.TARGETS:
            t = trades_full_two_days(self._root, name, self._day)
            for fld in FL.TRADE_F:
                d[fld] = np.asarray(t[fld][BARS_PER_DAY:], np.float32)
            B, A = book_depth(self._root, name, self._day)
            d["book_bid"], d["book_ask"] = np.asarray(B, np.float32), np.asarray(A, np.float32)
        self._mem[name] = d
        return d

    def _arr(self, name, field, dtype=float):
        if name is None or field not in self._load(name):
            return np.full(self.n, np.nan) if dtype is float else np.zeros(self.n, bool)
        return np.array(self._load(name)[field][: self.n], dtype=dtype)

    def book(self, side, m=None):
        if side not in ("bid", "ask"):
            raise ValueError("side = 'bid' или 'ask'")
        name = self._m(m)
        if name not in FL.TARGETS:
            raise ValueError("стакан есть только по 4 перпам")
        k = (self.n + FL.STEP - 1) // FL.STEP
        B = np.array(self._load(name)["book_" + side][:k], float)
        return np.repeat(B, FL.STEP, axis=0)[: self.n]


def compute_v6(root, inst, date, cache=None):
    """Матрица (172_800 × 12) на сетке 500 мс дня `date`."""
    cache = {} if cache is None else cache
    ctx = MemCtx(root, date, inst, cache)
    sel = np.arange(0, BARS_PER_DAY, STEP)
    cols = []
    for k, f in _funcs().items():
        with np.errstate(all="ignore"):
            v = np.asarray(f(ctx), dtype=float)
        if v.shape != (BARS_PER_DAY,):
            raise ValueError(f"признак агента {k}: длина {v.shape}, ожидается {BARS_PER_DAY}")
        cols.append(v[sel])
    X = np.column_stack(cols)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
