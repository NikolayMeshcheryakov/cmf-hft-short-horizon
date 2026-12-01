"""Блок признаков v6b — 12 НОВЫХ признаков агента из второго запуска (подтвердились на днях валидации
на ≥ 2 монетах, не дубли блока v6). Устроен как v6: тот же контекст ctx (features_v6.MemCtx — сырые
котировки, сделки и стакан, float32, как на стенде), код признаков выполняется в песочнице
feature_lab.load_feature. На сетку 500 мс берётся бар 5·r. NaN → 0.

Код признаков — файлы feats_v6b\\<имя>.py рядом с этим файлом, дословные копии из D:\\hft\\agent\\confirmed
(run_v6b.ps1 копирует их сам). Отпечаток версии (fversion.V6BHASH) включает эти файлы.
"""
import os

import numpy as np

from features import BARS_PER_DAY, STEP
from features_v6 import MemCtx
import feature_lab as FL

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(HERE, "feats_v6b")
V6B_LIST = [
    "lead_quote_imbalance_accel_sol_pepe", "ewm_imb_change_leader_interact", "trade_depletion_refill_impact",
    "funding_basis_ewm_decay_2", "trade_intensity_queue_pressure_accel", "refill_asymmetry_momentum_diff",
    "microstructure_trade_pick_acceleration", "frozen_book_imbalance_accel", "lead_imbalance_momentum_vol_regime_2",
    "leader_vwap_slippage_pick_zscore", "weighted_book_churn_5", "mid_tick_persistence_ratio",
]
V6B_NAMES = ["ag_" + k for k in V6B_LIST]
CODE_FILES = [os.path.join("feats_v6b", k + ".py") for k in V6B_LIST]
_FUNCS = {}


def _funcs():
    if not _FUNCS:
        miss = [f for f in CODE_FILES if not os.path.isfile(os.path.join(HERE, f))]
        if miss:
            raise FileNotFoundError(f"нет кода признаков v6b: {miss[:3]}… (скопируйте из D:\\hft\\agent\\confirmed)")
        for k, f in zip(V6B_LIST, CODE_FILES):
            with open(os.path.join(HERE, f), encoding="utf-8") as fh:
                _FUNCS[k] = FL.load_feature(fh.read())
    return _FUNCS


def compute_v6b(root, inst, date, cache=None):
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
