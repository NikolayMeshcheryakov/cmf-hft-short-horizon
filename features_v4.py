"""Блок признаков v4 — из анализа остатка ансамбля (research2.py, раздел D: что модель ещё упускает)
и проверки Грейнджера (раздел B: кто кого ведёт). Дополнение к base + v2 + v3 (те файлы не меняются).

Правила те же: в момент t только данные с ts <= t; окна только назад; протягивание вперёд; статистики
«по дню» — только по вчерашнему дню (он целиком в прошлом). Котировка рынка считается живой, если
валидная строка book/bbo пришла не раньше 1 с назад (как в v3); иначе признак = 0.

Группы (окна в барах по 100 мс):
  1. Быстрые доходности (б.п.) за 100 / 200 / 300 мс — в остатке ансамбля осталось +0.012…+0.021:
       own_ret_1/2/3             свой перп
       lead1_ret_1/2/3, lead1_avail   первый ведущий рынок (по условному Грейнджеру, раздел B):
                                 BTC ← BTCUSD1, ETH ← ETHUSD1, SOL ← ETH-перп, PEPE ← 1000PEPEUSDC-перп
       lead2_ret_1/2/3, lead2_avail   второй: BTC ← ETH-перп, ETH ← BTC-перп, SOL ← SOLUSDC, PEPE ← ETH-перп
     Доходность считается, только если рынок жил на всём отрезке [t − k, t].
  2. Быстрое отклонение разрыва цен с рынками той же монеты (остаток +0.009…+0.014 на 2 с и 8 с):
       alt1_gapdev_50/150/600, alt2_gapdev_50/150/600 — разрыв g = ln mid_alt − ln mid_перпа (б.п.)
       минус его среднее за 5 / 15 / 60 с (по живым точкам окна, нужно ≥ половины окна). Курс стейблкоина
       не нужен: за 60 с он почти не меняется и вычитается вместе со средним.
       Рынки: BTC/ETH/SOL — спот к USDC (alt1) и к FDUSD (alt2); PEPE — 1000PEPEUSDC-перп и спот PEPEUSDT.
  3. Imbalance «по цене» (раздел Q5 research.py: +0.048 сверх imb1 на 500 мс):
       pdi_05, pdi_10 — сколько б.п. от mid нужно пройти по ask, чтобы набрать объём N, минус то же по bid;
       N = 0.5× / 1× медианы объёма до 2 б.п. (средняя сторона) за ВЧЕРАШНИЙ день; корзины номинальные.
  4. Медленный базис (в остатке на 2 с и 8 с: уровень базиса −0.009…−0.014 — недоиспользованный возврат):
       sbasis_dev_3000 — базис перп − спот USDT минус его среднее за 5 мин (по живым точкам, ≥ половины окна).
"""
import numpy as np

from common import NOMINAL_BUCKET_EDGES
from features import BARS_PER_DAY, STEP, book_depth, lag, prev_date, quotes_two_days, rsum
from features_v2 import rmean_valid
from features_v3 import SPOT_USDT, quotes_raw_two_days

LEADS = {
    "BTCUSDT_PERP": ("BTCUSD1_SPOT", "ETHUSDT_PERP"),
    "ETHUSDT_PERP": ("ETHUSD1_SPOT", "BTCUSDT_PERP"),
    "SOLUSDT_PERP": ("ETHUSDT_PERP", "SOLUSDC_SPOT"),
    "1000PEPEUSDT_PERP": ("1000PEPEUSDC_PERP", "ETHUSDT_PERP"),
}
GAP_ALTS = {
    "BTCUSDT_PERP": ("BTCUSDC_SPOT", "BTCFDUSD_SPOT"),
    "ETHUSDT_PERP": ("ETHUSDC_SPOT", "ETHFDUSD_SPOT"),
    "SOLUSDT_PERP": ("SOLUSDC_SPOT", "SOLFDUSD_SPOT"),
    "1000PEPEUSDT_PERP": ("1000PEPEUSDC_PERP", "PEPEUSDT_SPOT"),
}
# спот PEPE котируется за 1 PEPE, перп — за 1000 PEPE
PRICE_MULT = {"PEPEUSDT_SPOT": 1000.0}
RET_BARS = (1, 2, 3)
GAP_WINDOWS = (50, 150, 600)
PDI_MULTS = (("05", 0.5), ("10", 1.0))
NEAR_BUCKETS = 4                 # объём до 2 б.п. от mid (корзины 0–0.5, 0.5–1, 1–1.5, 1.5–2)
BASIS_WINDOW = 3000              # 5 мин
MIN_PREV_ROWS = 1000             # строк book за вчера, чтобы медиана объёма считалась


def v4_names():
    n = [f"own_ret_{k}" for k in RET_BARS]
    for j in (1, 2):
        n += [f"lead{j}_ret_{k}" for k in RET_BARS] + [f"lead{j}_avail"]
    for j in (1, 2):
        n += [f"alt{j}_gapdev_{w}" for w in GAP_WINDOWS]
    n += [f"pdi_{lab}" for lab, _ in PDI_MULTS]
    n += [f"sbasis_dev_{BASIS_WINDOW}"]
    return n


V4_NAMES = v4_names()


def live_ret(logp, fresh, k):
    """Доходность за k баров (б.п.), только если рынок жил на всём отрезке [t − k, t]; иначе NaN."""
    cont = rsum(fresh.astype(float), k + 1) >= k + 1
    return np.where(cont, (logp - lag(logp, k)) * 1e4, np.nan)


def raw_logmid(root, market, date, cache):
    b, a, bq, aq, fresh = quotes_raw_two_days(root, market, date, cache)
    with np.errstate(invalid="ignore", divide="ignore"):
        lm = np.log((b + a) / 2 * PRICE_MULT.get(market, 1.0))
    return lm, fresh & np.isfinite(lm)


def dist_to_volume(C, N, E):
    """По накопленным объёмам C (n × корзины): б.п. до первой корзины, где объём ≥ N (нет — 1.5× край)."""
    hit = C >= N
    return np.where(hit.any(1), E[np.argmax(hit, 1)], E[-1] * 1.5)


def compute_v4(root, inst, date, cache=None):
    """Матрица (172_800 × len(V4_NAMES)) на сетке 500 мс дня `date`. NaN → 0 в самом конце."""
    cache = {} if cache is None else cache
    c = {}

    # ---- 1. быстрые доходности
    _, bid, ask, _, _ = quotes_two_days(root, inst, date, cache)      # как в base: ret_5 и т.п.
    with np.errstate(invalid="ignore", divide="ignore"):
        own = np.log((bid + ask) / 2)
    for k in RET_BARS:
        c[f"own_ret_{k}"] = (own - lag(own, k)) * 1e4
    for j, m in enumerate(LEADS[inst], 1):
        lm, fr = raw_logmid(root, m, date, cache)
        for k in RET_BARS:
            c[f"lead{j}_ret_{k}"] = live_ret(lm, fr, k)
        c[f"lead{j}_avail"] = (rsum(fr.astype(float), RET_BARS[-1] + 1) >= RET_BARS[-1] + 1).astype(float)

    # ---- 2. быстрое отклонение разрыва (оба рынка живы в момент t; среднее — по живым точкам окна)
    plm, pfr = raw_logmid(root, inst, date, cache)
    for j, m in enumerate(GAP_ALTS[inst], 1):
        lm, fr = raw_logmid(root, m, date, cache)
        ok = fr & pfr
        g = np.where(ok, (lm - plm) * 1e4, np.nan)
        for w in GAP_WINDOWS:
            c[f"alt{j}_gapdev_{w}"] = np.where(ok, g - rmean_valid(g, w), np.nan)

    # ---- 4. медленный базис к споту USDT (живы оба)
    sname, _ = SPOT_USDT[inst]
    slm, sfr = raw_logmid(root, sname, date, cache)
    ok = pfr & sfr
    sb = np.where(ok, (plm - slm) * 1e4, np.nan)
    c[f"sbasis_dev_{BASIS_WINDOW}"] = np.where(ok, sb - rmean_valid(sb, BASIS_WINDOW), np.nan)

    sel = BARS_PER_DAY + np.arange(0, BARS_PER_DAY, STEP)
    out = {k: v[sel] for k, v in c.items()}

    # ---- 3. imbalance по цене (book уже на сетке 500 мс); масштаб объёма — по вчерашнему дню
    E = np.array(NOMINAL_BUCKET_EDGES, np.float64)
    Bp, Ap = book_depth(root, inst, prev_date(date))
    okp = np.isfinite(Bp).all(1) & np.isfinite(Ap).all(1)
    near = 0.5 * (Bp[okp, :NEAR_BUCKETS].sum(1) + Ap[okp, :NEAR_BUCKETS].sum(1))
    base_vol = float(np.median(near)) if okp.sum() >= MIN_PREV_ROWS else np.nan
    B, A = book_depth(root, inst, date)
    okb = np.isfinite(B).all(1) & np.isfinite(A).all(1)
    cB, cA = np.cumsum(np.nan_to_num(B), 1), np.cumsum(np.nan_to_num(A), 1)
    for lab, mult in PDI_MULTS:
        if np.isfinite(base_vol) and base_vol > 0:
            N = mult * base_vol
            v = dist_to_volume(cA, N, E) - dist_to_volume(cB, N, E)
            out[f"pdi_{lab}"] = np.where(okb, v, np.nan)
        else:
            out[f"pdi_{lab}"] = np.full(len(B), np.nan)

    X = np.column_stack([out[k] for k in V4_NAMES])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
