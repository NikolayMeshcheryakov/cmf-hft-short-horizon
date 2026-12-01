"""Блок признаков v7 — после защиты 14.11: то, что у других участников дало прирост, а у нас не было.
Дополнение к base + v2 + v3 + v4 + v5 (те файлы не меняются; v6 — имя блока признаков агента).

Источники:
  С. Мурылев, v3 (прирост ridge ×1e-3): опережение 3.10, состояние стакана 1.32, разрывы со стейблкоинами 1.26,
      признаки по каждому соседу отдельно 0.15. У нас опережение было только по двум ведущим рынкам (v4).
  В. Трохин: поток сделок и доходности соседей за 100…2000 мс, возраст котировки соседнего рынка,
      стоимость исполнения по обеим сторонам (сумма и разность).
  К. Мукхия: стакан перпа замирает, пока спот и сделки идут; на «разморозке» цена прыгает на накопленный уход спота.
  Alexander E.: асимметричный спред (расстояние bid и ask до цены последней сделки), модуль скачков.

Правила те же: в момент t только данные с ts <= t; окна только назад; протягивание вперёд; статистики «по дню» —
только по вчерашнему дню. Соседний рынок используется, только если валидная строка пришла не раньше 1 с назад.

Слоты (имена одинаковы для всех инструментов; свой слот / отсутствующий рынок = 0):
  соседи-перпы  c ∈ {btc, eth, sol, pepe}
  рынки своей монеты o1..o4: спот USDT, USDC, FDUSD, USD1 (PEPE: o1 = спот PEPEUSDT, o2 = перп 1000PEPEUSDC)

Признаки (бары по 100 мс):
  1. Опережение по каждому рынку (б.п.):  p_{c}_ret_1/2/5,  o{j}_ret_1/2/5
  2. Состояние и поток по каждому соседу:  p_{c}_qi (дисбаланс верха), p_{c}_tfi_1/5 (нетто-поток сделок /
     средний объём бара за 5 мин), p_{c}_bk (дисбаланс объёма до 2 б.п.);  o3_qi, o4_qi, o1_tfi_1/5, o1_bk,
     o1_age_s (сколько секунд не менялся mid спота USDT, до 5 с)
  3. Сводный разрыв: fair_gapdev_50/600 — среднее по живым рынкам монеты (ln mid_рынка − ln mid_перпа, б.п.)
     минус его среднее за 5 / 60 с;  fair_n — сколько рынков живо
  4. Свой стакан по глубине: bk_imb_1/2/4/5/7 — (V_b − V_a)/(V_b + V_a) накопленно до 0.5/1/2/10/30 б.п.;
     bk_dimb_1/4 — изменение bk_imb_4 за 0.5 / 2 с; bk_thin — ln(объём до 2 б.п. / медиана за вчера);
     pdd_10 — сумма расстояний до объёма N по bid и ask (в v4 была только разность pdi_10)
  5. Заморозка: frz_s = ln(1 + секунд без изменения своей котировки), frz_trades = ln(1 + баров со своими
     сделками за это время), frz_drift — уход спота USDT (б.п.) с момента последнего изменения своей котировки
     (0, пока котировка менялась меньше 1 с назад)
  6. Асимметричный спред: lt_bid = (цена последней сделки − bid), lt_ask = (ask − цена последней сделки), б.п.
  7. Модуль скачков: absret_5 = |доходность за 0.5 с|, absret_ewm = EWMA |доходности за 100 мс| (полураспад 5 с)
     к EWMA с полураспадом 5 мин
  8. Время: tod_sin, tod_cos (час суток UTC), is_weekend
"""
import datetime as dt

import numpy as np

from common import NOMINAL_BUCKET_EDGES, TARGET_INSTRUMENTS
from features import BARS_PER_DAY, EPS, STEP, book_depth, ffill, lag, prev_date, quotes_two_days, rsum, trades_two_days
from features_v2 import SHORT, bars_since, last_index, rmean_valid, trades_full_two_days
from features_v3 import quotes_raw_two_days
from features_v4 import MIN_PREV_ROWS, NEAR_BUCKETS, dist_to_volume, live_ret, raw_logmid
from features_v5 import ewma

OWN = {
    "BTCUSDT_PERP": ("BTCUSDT_SPOT", "BTCUSDC_SPOT", "BTCFDUSD_SPOT", "BTCUSD1_SPOT"),
    "ETHUSDT_PERP": ("ETHUSDT_SPOT", "ETHUSDC_SPOT", "ETHFDUSD_SPOT", "ETHUSD1_SPOT"),
    "SOLUSDT_PERP": ("SOLUSDT_SPOT", "SOLUSDC_SPOT", "SOLFDUSD_SPOT", None),
    "1000PEPEUSDT_PERP": ("PEPEUSDT_SPOT", "1000PEPEUSDC_PERP", None, None),
}
RET_BARS = (1, 2, 5)
TFI_BARS = (1, 5)
VOL_WINDOW = 3000            # 5 мин
TFI_CLIP = 50.0
RET_CLIP = 200.0             # б.п.
GAP_WINDOWS = (50, 600)
BK_LEVELS = (1, 2, 4, 5, 7)  # накопленно до 0.5 / 1 / 2 / 10 / 30 б.п.
AGE_CAP_BARS = 50
LT_MAX_AGE_S = 10.0
LT_CLIP = 50.0
FRZ_MIN_BARS = 10            # уход спота считаем, когда своя котировка не менялась ≥ 1 с
COINS = [SHORT[i] for i in TARGET_INSTRUMENTS]


def v7_names():
    n = []
    for c in COINS:
        n += [f"p_{c}_ret_{k}" for k in RET_BARS]
    for j in range(1, 5):
        n += [f"o{j}_ret_{k}" for k in RET_BARS]
    for c in COINS:
        n += [f"p_{c}_qi"] + [f"p_{c}_tfi_{k}" for k in TFI_BARS] + [f"p_{c}_bk"]
    n += ["o3_qi", "o4_qi"] + [f"o1_tfi_{k}" for k in TFI_BARS] + ["o1_bk", "o1_age_s"]
    n += [f"fair_gapdev_{w}" for w in GAP_WINDOWS] + ["fair_n"]
    n += [f"bk_imb_{k}" for k in BK_LEVELS] + ["bk_dimb_1", "bk_dimb_4", "bk_thin", "pdd_10"]
    n += ["frz_s", "frz_trades", "frz_drift"]
    n += ["lt_bid", "lt_ask"]
    n += ["absret_5", "absret_ewm"]
    n += ["tod_sin", "tod_cos", "is_weekend"]
    return n


V7_NAMES = v7_names()


def _qi(root, market, date, cache):
    b, a, bq, aq, fresh = quotes_raw_two_days(root, market, date, cache)
    with np.errstate(invalid="ignore"):
        q = (bq - aq) / (bq + aq + EPS)
    return np.where(fresh & np.isfinite(q), q, np.nan)


def _tfi(root, market, date):
    buy, sell = trades_two_days(root, market, date)
    avg = rsum(buy + sell, VOL_WINDOW) / VOL_WINDOW
    return {k: np.clip(rsum(buy - sell, k) / (avg + EPS), -TFI_CLIP, TFI_CLIP) for k in TFI_BARS}


def _near_imb(root, market, date, level=NEAR_BUCKETS):
    """Дисбаланс накопленного объёма до `level` корзин на сетке 500 мс дня (NaN, где строки book нет)."""
    B, A = book_depth(root, market, date)
    ok = np.isfinite(B).all(1) & np.isfinite(A).all(1)
    b, a = np.nan_to_num(B[:, :level]).sum(1), np.nan_to_num(A[:, :level]).sum(1)
    return np.where(ok & (b + a > 0), (b - a) / (b + a + EPS), np.nan)


def compute_v7(root, inst, date, cache=None):
    """Матрица (172_800 × len(V7_NAMES)) на сетке 500 мс дня `date`. NaN → 0 в самом конце."""
    cache = {} if cache is None else cache
    c, out = {}, {}
    nbar = 2 * BARS_PER_DAY
    zero = np.zeros(nbar)
    sel = BARS_PER_DAY + np.arange(0, BARS_PER_DAY, STEP)
    n500 = len(sel)

    # ---- 1–2. соседи-перпы
    for p in TARGET_INSTRUMENTS:
        s = SHORT[p]
        if p == inst:
            for k in RET_BARS:
                c[f"p_{s}_ret_{k}"] = zero
            c[f"p_{s}_qi"] = zero
            for k in TFI_BARS:
                c[f"p_{s}_tfi_{k}"] = zero
            out[f"p_{s}_bk"] = np.zeros(n500)
            continue
        lm, fr = raw_logmid(root, p, date, cache)
        for k in RET_BARS:
            c[f"p_{s}_ret_{k}"] = np.clip(live_ret(lm, fr, k), -RET_CLIP, RET_CLIP)
        c[f"p_{s}_qi"] = _qi(root, p, date, cache)
        t = _tfi(root, p, date)
        for k in TFI_BARS:
            c[f"p_{s}_tfi_{k}"] = t[k]
        out[f"p_{s}_bk"] = _near_imb(root, p, date)

    # ---- 1–3. рынки своей монеты
    plm, pfr = raw_logmid(root, inst, date, cache)
    gsum = {w: np.zeros(nbar) for w in GAP_WINDOWS}
    gcnt = np.zeros(nbar)
    for j, m in enumerate(OWN[inst], 1):
        if m is None:
            for k in RET_BARS:
                c[f"o{j}_ret_{k}"] = zero
            if j in (3, 4):
                c[f"o{j}_qi"] = zero
            continue
        lm, fr = raw_logmid(root, m, date, cache)
        for k in RET_BARS:
            c[f"o{j}_ret_{k}"] = np.clip(live_ret(lm, fr, k), -RET_CLIP, RET_CLIP)
        if j in (3, 4):
            c[f"o{j}_qi"] = _qi(root, m, date, cache)
        ok = fr & pfr
        g = np.where(ok, (lm - plm) * 1e4, np.nan)
        live = np.ones(nbar, bool)
        devs = {}
        for w in GAP_WINDOWS:
            devs[w] = np.where(ok, g - rmean_valid(g, w), np.nan)
            live &= np.isfinite(devs[w])
        for w in GAP_WINDOWS:
            gsum[w] += np.where(live, devs[w], 0.0)
        gcnt += live
        if j == 1:
            t = _tfi(root, m, date)
            for k in TFI_BARS:
                c[f"o1_tfi_{k}"] = t[k]
            with np.errstate(invalid="ignore"):
                chg = np.r_[False, lm[1:] != lm[:-1]] & np.isfinite(lm) & np.isfinite(lag(lm, 1))
            age = np.minimum(np.nan_to_num(bars_since(chg), nan=AGE_CAP_BARS), AGE_CAP_BARS) / 10
            c["o1_age_s"] = np.where(fr, age, AGE_CAP_BARS / 10)
            out["o1_bk"] = _near_imb(root, m, date)
            spot_lm, spot_fr = lm, fr
    for w in GAP_WINDOWS:
        c[f"fair_gapdev_{w}"] = np.where(gcnt > 0, gsum[w] / np.maximum(gcnt, 1), np.nan)
    c["fair_n"] = gcnt

    # ---- 5. заморозка своей котировки (котировки — как в base: протянутые)
    ts, bid, ask, bq, aq = quotes_two_days(root, inst, date, cache)
    mid = (bid + ask) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        logmid = np.log(mid)
        q_chg = np.r_[False, (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1]) |
                      (bq[1:] != bq[:-1]) | (aq[1:] != aq[:-1])] & np.isfinite(mid)
    since = bars_since(q_chg)                                  # NaN до первого изменения
    c["frz_s"] = np.log1p(np.nan_to_num(since, nan=0.0) / 10)
    t = trades_full_two_days(root, inst, date)
    had = ((t["buy_qty"] + t["sell_qty"]) > 0).astype(float)
    ch = np.cumsum(had)
    li = last_index(q_chg)
    c["frz_trades"] = np.log1p(np.where(li >= 0, ch - ch[np.maximum(li, 0)], 0.0))
    s_ff = ffill(np.where(spot_fr, spot_lm, np.nan))           # последний живой лог-mid спота
    with np.errstate(invalid="ignore"):
        drift = (s_ff - s_ff[np.maximum(li, 0)]) * 1e4
    okd = (li >= 0) & (np.nan_to_num(since, nan=0.0) >= FRZ_MIN_BARS) & spot_fr & np.isfinite(drift)
    c["frz_drift"] = np.clip(np.where(okd, drift, 0.0), -RET_CLIP, RET_CLIP)

    # ---- 6. асимметричный спред: bid и ask относительно цены последней сделки
    bl, sl = t["buy_last_ms"], t["sell_last_ms"]
    hb = (t["buy_n"] > 0) & np.isfinite(t["buy_vwap"])
    hs = (t["sell_n"] > 0) & np.isfinite(t["sell_vwap"])
    with np.errstate(invalid="ignore"):
        buy_later = hb & (~hs | (np.nan_to_num(bl, nan=np.inf) <= np.nan_to_num(sl, nan=np.inf)))
    px = np.where(buy_later, t["buy_vwap"], np.where(hs, t["sell_vwap"], np.nan))
    tt = np.where(buy_later, t["ts"] - np.nan_to_num(bl), np.where(hs, t["ts"] - np.nan_to_num(sl), np.nan))
    last_px, last_t = ffill(px), ffill(tt)
    with np.errstate(invalid="ignore", divide="ignore"):
        okl = np.isfinite(last_px) & ((ts - last_t) / 1000 <= LT_MAX_AGE_S) & np.isfinite(mid) & (mid > 0)
        c["lt_bid"] = np.where(okl, np.clip((last_px - bid) / mid * 1e4, -LT_CLIP, LT_CLIP), np.nan)
        c["lt_ask"] = np.where(okl, np.clip((ask - last_px) / mid * 1e4, -LT_CLIP, LT_CLIP), np.nan)

    # ---- 7. модуль скачков
    r1 = np.nan_to_num((logmid - lag(logmid, 1)) * 1e4)
    c["absret_5"] = np.abs(np.nan_to_num((logmid - lag(logmid, 5)) * 1e4))
    c["absret_ewm"] = np.clip(ewma(np.abs(r1), 50) / (ewma(np.abs(r1), VOL_WINDOW) + 1e-6), 0.0, 50.0)

    # ---- 8. время (сетка одинакова для всех дней)
    sec = (np.arange(BARS_PER_DAY) / 10.0)[::STEP]
    ang = 2 * np.pi * sec / 86_400.0
    out["tod_sin"], out["tod_cos"] = np.sin(ang), np.cos(ang)
    out["is_weekend"] = np.full(n500, float(dt.date.fromisoformat(date).weekday() >= 5))

    for k, v in c.items():
        out[k] = v[sel]

    # ---- 4. свой стакан по глубине (book на сетке 500 мс); масштаб — по вчерашнему дню
    E = np.array(NOMINAL_BUCKET_EDGES, np.float64)
    B, A = book_depth(root, inst, date)
    okb = np.isfinite(B).all(1) & np.isfinite(A).all(1)
    cB, cA = np.cumsum(np.nan_to_num(B), 1), np.cumsum(np.nan_to_num(A), 1)
    for k in BK_LEVELS:
        b, a = cB[:, k - 1], cA[:, k - 1]
        out[f"bk_imb_{k}"] = np.where(okb & (b + a > 0), (b - a) / (b + a + EPS), np.nan)
    i4 = out["bk_imb_4"]
    out["bk_dimb_1"] = i4 - lag(i4, 1)
    out["bk_dimb_4"] = i4 - lag(i4, 4)
    Bp, Ap = book_depth(root, inst, prev_date(date))
    okp = np.isfinite(Bp).all(1) & np.isfinite(Ap).all(1)
    nearp = 0.5 * (Bp[okp, :NEAR_BUCKETS].sum(1) + Ap[okp, :NEAR_BUCKETS].sum(1))
    base_vol = float(np.median(nearp)) if okp.sum() >= MIN_PREV_ROWS else np.nan
    if np.isfinite(base_vol) and base_vol > 0:
        near = 0.5 * (cB[:, NEAR_BUCKETS - 1] + cA[:, NEAR_BUCKETS - 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            out["bk_thin"] = np.where(okb, np.clip(np.log((near + EPS) / base_vol), -5.0, 5.0), np.nan)
        out["pdd_10"] = np.where(okb, dist_to_volume(cA, base_vol, E) + dist_to_volume(cB, base_vol, E), np.nan)
    else:
        out["bk_thin"] = np.full(n500, np.nan)
        out["pdd_10"] = np.full(n500, np.nan)

    X = np.column_stack([out[k] for k in V7_NAMES])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
