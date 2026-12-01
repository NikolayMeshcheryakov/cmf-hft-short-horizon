"""Блок признаков v5 — то, чего у нас не было по сравнению с факторами из работы С. Мурылева (защита 08.11),
плюс медленная версия разрыва с рынками той же монеты. Дополнение к base + v2 + v3 + v4 (те файлы не меняются).

Правила те же: в момент t только данные с ts <= t; окна и сглаживания только назад (EWMA считается слева
направо по кускам фиксированной длины — обрезка дня после T не меняет значений до T); протягивание вперёд.
Котировка соседнего рынка используется, только если валидная строка book/bbo пришла не раньше 1 с назад.

Признаки (бары по 100 мс):
  1. Дисбаланс стакана других фьючерсов (у Мурылева фактор №1, сильнее всего для PEPE и SOL):
       peer_qi        среднее imb1 трёх других целевых перпов (по живым; нет живых — 0)
       peer_qi_20     его среднее за 2 с
       peer_dqi_5     изменение peer_qi за 0.5 с
  2. Гонка очередей (Cont–Kukanov): какая очередь лучшей цены кончится раньше при текущем темпе ударов:
       queue_race_H = ln(q_bid / EWMA(поток продаж)) − ln(q_ask / EWMA(поток покупок)), полураспад H баров
       queue_race_50 (5 с), queue_race_300 (30 с); поток — объём агрессивных сделок за бар,
       к потоку добавляется 1% EWMA полного потока за 5 мин (чтобы тихий рынок не давал бесконечностей).
  3. Свежий поток сделок: tfi_1, tfi_2 — (покупки − продажи) за последние 100 / 200 мс,
       делённые на средний объём за бар за последние 5 мин.
  4. Медленное отклонение разрыва цен с рынками той же монеты (у Мурылева сильнее всего на 8 с):
       alt1_gapdev_ewm, alt2_gapdev_ewm — разрыв ln mid_alt − ln mid_перпа (б.п.) минус его EWMA
       с полураспадом 5 мин по живым точкам (в v4 — окна до 60 с). Рынки те же, что в v4 (GAP_ALTS).
"""
import numpy as np

from common import TARGET_INSTRUMENTS
from features import BARS_PER_DAY, EPS, STEP, lag, quotes_two_days, rsum
from features_v2 import rmean_valid, trades_full_two_days
from features_v4 import GAP_ALTS, raw_logmid
from features_v3 import quotes_raw_two_days

RACE_HL = (50, 300)
TFI_BARS = (1, 2)
VOL_WINDOW = 3000            # 5 мин
GAP_HL = 3000                # 5 мин
FLOW_FLOOR = 0.01
RACE_CLIP = 12.0
TFI_CLIP = 50.0
EWM_CHUNK = 1000


def v5_names():
    n = ["peer_qi", "peer_qi_20", "peer_dqi_5"]
    n += [f"queue_race_{h}" for h in RACE_HL]
    n += [f"tfi_{k}" for k in TFI_BARS]
    n += ["alt1_gapdev_ewm", "alt2_gapdev_ewm"]
    return n


V5_NAMES = v5_names()


def ewma(x, hl):
    """EWMA с полураспадом hl баров: y_t = a·y_{t−1} + (1−a)·x_t, y_{−1} = 0. x без NaN.

    Считается кусками по EWM_CHUNK баров слева направо; внутри куска — через cumsum, границы кусков
    привязаны к началу массива, поэтому значение в точке i зависит только от x[0..i] и не меняется,
    если массив обрезать после i."""
    x = np.asarray(x, np.float64)
    a = 0.5 ** (1.0 / hl)
    n = len(x)
    out = np.empty(n)
    j = np.arange(EWM_CHUNK, dtype=np.float64)
    pw = a ** j                      # a^j
    ipw = a ** (-j)                  # a^-j (для hl ≥ 50 и куска 1000: ≤ 2^20)
    prev = 0.0
    for s in range(0, n, EWM_CHUNK):
        e = min(s + EWM_CHUNK, n)
        m = e - s
        c = np.cumsum(x[s:e] * ipw[:m])
        y = (1 - a) * pw[:m] * c + prev * a * pw[:m]
        out[s:e] = y
        prev = y[-1]
    return out


def ewma_valid(x, hl, min_w=0.5):
    """EWMA только по конечным значениям x; NaN, где доля «живых» (EWMA флага) меньше min_w."""
    ok = np.isfinite(x)
    num = ewma(np.where(ok, x, 0.0), hl)
    den = ewma(ok.astype(np.float64), hl)
    return np.where(den >= min_w, num / np.maximum(den, EPS), np.nan)


def compute_v5(root, inst, date, cache=None):
    """Матрица (172_800 × len(V5_NAMES)) на сетке 500 мс дня `date`. NaN → 0 в самом конце."""
    cache = {} if cache is None else cache
    c = {}

    # ---- 1. дисбаланс других фьючерсов (только живые котировки)
    s = None
    for p in TARGET_INSTRUMENTS:
        if p == inst:
            continue
        b, a, bq, aq, fresh = quotes_raw_two_days(root, p, date, cache)
        with np.errstate(invalid="ignore"):
            q = (bq - aq) / (bq + aq + EPS)
        ok = fresh & np.isfinite(q)
        if s is None:
            s, n = np.zeros(len(q)), np.zeros(len(q))
        s += np.where(ok, q, 0.0)
        n += ok
    peer = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    c["peer_qi"] = peer
    c["peer_qi_20"] = rmean_valid(peer, 20)
    c["peer_dqi_5"] = peer - lag(peer, 5)

    # ---- 2 и 3. гонка очередей и свежий поток (свои котировки — как в base, протянутые)
    _, bid, ask, bq, aq = quotes_two_days(root, inst, date, cache)
    t = trades_full_two_days(root, inst, date)
    buy, sell = t["buy_qty"], t["sell_qty"]
    tot = buy + sell
    floor = FLOW_FLOOR * ewma(tot, VOL_WINDOW) + EPS
    with np.errstate(invalid="ignore", divide="ignore"):
        for h in RACE_HL:
            fb, fs = ewma(buy, h) + floor, ewma(sell, h) + floor
            r = np.log(bq + EPS) - np.log(fs) - (np.log(aq + EPS) - np.log(fb))
            c[f"queue_race_{h}"] = np.clip(r, -RACE_CLIP, RACE_CLIP)
    avg = rsum(tot, VOL_WINDOW) / VOL_WINDOW
    for k in TFI_BARS:
        net = rsum(buy - sell, k)
        c[f"tfi_{k}"] = np.clip(net / (avg + EPS), -TFI_CLIP, TFI_CLIP)

    # ---- 4. медленное отклонение разрыва с рынками той же монеты
    plm, pfr = raw_logmid(root, inst, date, cache)
    for j, m in enumerate(GAP_ALTS[inst], 1):
        lm, fr = raw_logmid(root, m, date, cache)
        ok = fr & pfr
        g = np.where(ok, (lm - plm) * 1e4, np.nan)
        c[f"alt{j}_gapdev_ewm"] = np.where(ok, g - ewma_valid(g, GAP_HL), np.nan)

    sel = BARS_PER_DAY + np.arange(0, BARS_PER_DAY, STEP)
    X = np.column_stack([c[k][sel] for k in V5_NAMES])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
