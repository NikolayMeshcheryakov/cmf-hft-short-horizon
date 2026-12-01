"""Стенд для AI-агента, который сам строит признаки (идея Андрея с лекции 08.11, «третий подход»).

Агент (agent_loop.py) присылает код признака — функцию feature(ctx) на сетке 100 мс одного дня. Стенд:
  1. проверяет код (песочница): без import, без файлов/сети, только numpy-функции из белого списка и API ctx;
  2. причинность: признак, посчитанный на дне, обрезанном в случайный момент T, обязан совпасть с полным
     до момента T (как causality_check для нашей модели);
  3. не дубль ли он: корреляция с каждым из наших признаков (все блоки кэша) и R² линейной регрессии на все
     наши признаки + уже принятые признаки агента; дубль, если max|corr| > 0.9 или R² > 0.8;
  4. польза: частная корреляция признака с таргетом при известном прогнозе ансамбля (= с остатком ансамбля),
     по дням внутренней проверки (май–июль), по 12 клеткам, 95% интервал бутстрепом по дням.
Валидацию (июль–сентябрь) стенд не трогает — она остаётся честной для проверки принятых признаков.

Подготовка данных (один раз, ~10–20 мин, ~1.5 ГБ на D):
  py -3.13 feature_lab.py prep --weights results\\ens20a_weights.json
Оценка одного кода (так его вызывает agent_loop.py, в отдельном процессе с ограничением по времени):
  py -3.13 feature_lab.py eval --code cand.py --name my_feat --json out.json
Проверка стенда на трёх встроенных примерах (без LLM):
  py -3.13 feature_lab.py selftest
"""
import argparse
import ast
import json
import math
import os
import re
import sys
import time

import numpy as np

STAGE = r"D:\hft\agent\stage"
TARGETS = ["BTCUSDT_PERP", "ETHUSDT_PERP", "SOLUSDT_PERP", "1000PEPEUSDT_PERP"]
HORIZONS = ["y_500ms", "y_2s", "y_8s"]
SHORT = {"BTCUSDT_PERP": "BTC", "ETHUSDT_PERP": "ETH", "SOLUSDT_PERP": "SOL", "1000PEPEUSDT_PERP": "PEPE"}
MARKETS = TARGETS + ["BTCUSD1_SPOT", "ETHUSD1_SPOT", "BTCUSDC_SPOT", "ETHUSDC_SPOT", "SOLUSDC_SPOT",
                     "1000PEPEUSDC_PERP", "BTCUSDT_SPOT", "ETHUSDT_SPOT", "SOLUSDT_SPOT", "PEPEUSDT_SPOT"]
ALIAS = {
    "BTCUSDT_PERP": {"usd1": "BTCUSD1_SPOT", "usdc": "BTCUSDC_SPOT", "spot": "BTCUSDT_SPOT"},
    "ETHUSDT_PERP": {"usd1": "ETHUSD1_SPOT", "usdc": "ETHUSDC_SPOT", "spot": "ETHUSDT_SPOT"},
    "SOLUSDT_PERP": {"usd1": None, "usdc": "SOLUSDC_SPOT", "spot": "SOLUSDT_SPOT"},
    "1000PEPEUSDT_PERP": {"usd1": None, "usdc": "1000PEPEUSDC_PERP", "spot": "PEPEUSDT_SPOT"},
}
PERP = {"btc": "BTCUSDT_PERP", "eth": "ETHUSDT_PERP", "sol": "SOLUSDT_PERP", "pepe": "1000PEPEUSDT_PERP"}
BUCKETS_BP = [0.5, 1, 1.5, 2, 10, 20, 30, 40, 50, 75, 100]
N100 = 864_000          # баров по 100 мс в дне
STEP = 5                # 500 мс = 5 баров
TRADE_F = ["buy_qty", "sell_qty", "buy_n", "sell_n", "buy_vwap", "sell_vwap"]
DUP_CORR, DUP_R2 = 0.9, 0.8
MIN_EFFECT, MIN_SIG = 0.008, 2
MIN_INST = 2            # значим хотя бы на 2 монетах (AFML 11.5: закономерность одной бумаги — скорее ложное открытие)


# ====================================================================== песочница
NP_OK = {
    "abs", "absolute", "sign", "log", "log1p", "log2", "log10", "exp", "expm1", "sqrt", "square", "power", "where",
    "isfinite", "isnan", "isinf", "nan_to_num", "maximum", "minimum", "fmax", "fmin", "clip", "cumsum", "diff",
    "concatenate", "stack", "column_stack", "zeros", "ones", "full", "full_like", "zeros_like", "ones_like", "empty",
    "empty_like", "arange", "tanh", "arctan", "arctan2", "sinh", "cosh", "sum", "mean", "std", "var", "nanmean",
    "nansum", "nanstd", "nanmax", "nanmin", "max", "min", "inf", "nan", "pi", "e", "float64", "float32", "int64",
    "int32", "bool_", "searchsorted", "interp", "floor", "ceil", "round", "rint", "hypot", "logical_and",
    "logical_or", "logical_not", "greater", "less", "equal", "add", "subtract", "multiply", "divide", "true_divide",
    "accumulate", "errstate", "asarray", "array", "copy", "count_nonzero", "any", "all", "argmax", "argmin",
    "unique", "bincount", "convolve", "flatnonzero", "nonzero", "roll", "repeat", "tile", "percentile", "quantile",
    "median", "sort", "argsort", "dot", "outer", "cumprod", "prod", "isclose", "float_", "int_", "newaxis",
    "not_equal", "greater_equal", "less_equal", "logical_xor", "fabs", "cbrt", "reciprocal", "mod", "remainder",
    "fmod", "heaviside", "signbit", "trunc", "nanmedian", "nanargmax", "nanargmin", "nancumsum", "cov", "corrcoef",
    "minimum", "hstack", "vstack", "atleast_1d", "full", "isreal", "nanprod", "log1p", "deg2rad", "sin", "cos",
    "insert", "append", "delete", "pad", "diff", "where", "select", "piecewise", "isin", "ptp", "nanpercentile",
}
METH_OK = {"startswith", "endswith", "lower", "upper", "split", "replace", "get", "items", "keys", "values", "sum", "mean", "std", "var", "max", "min", "astype", "copy", "clip", "cumsum", "cumprod", "shape",
           "reshape", "ravel", "flatten", "any", "all", "argmax", "argmin", "size", "ndim", "T", "dtype", "fill",
           "nonzero", "round", "dot", "prod", "item", "tolist", "append", "real", "imag", "accumulate"}
CTX_OK = {"n", "target", "symbol", "self", "markets", "bid", "ask", "bidq", "askq", "fresh", "mid", "logmid", "spread_bps",
          "trades", "book", "rsum", "rmean", "rstd", "lag", "ffill", "ewm", "zscore", "safe_div", "has"}
BUILTINS_OK = {"abs": abs, "min": min, "max": max, "len": len, "range": range, "float": float, "int": int,
               "bool": bool, "sum": sum, "enumerate": enumerate, "zip": zip, "round": round, "list": list,
               "tuple": tuple, "dict": dict, "isinstance": isinstance, "True": True, "False": False, "None": None}
BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.AsyncFunctionDef,
                ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.Try, ast.Raise, ast.Delete)


_ODD_SPACES = dict.fromkeys(map(ord, "\u00a0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"), " ")
_ODD_SPACES.update(dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None))
_ODD_SPACES.update({ord("\u2212"): "-", ord("\u2018"): "'", ord("\u2019"): "'", ord("\u201c"): '"', ord("\u201d"): '"'})


def clean_code(code):
    """LLM иногда вставляет «узкие» пробелы, типографские минусы и кавычки — заменяем на обычные.
    Если функция названа не feature, а она одна на верхнем уровне (или последняя) — добавляем псевдоним."""
    code = code.translate(_ODD_SPACES)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if defs and "feature" not in defs and not any(
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "feature" for t in n.targets) for n in tree.body):
        code = code.rstrip() + f"\n\nfeature = {defs[-1]}\n"
    return code


def check_code(code):
    """→ None, если код допустим, иначе текст причины."""
    code = clean_code(code)
    if len(code) > 8000:
        return "код длиннее 8000 символов"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"синтаксическая ошибка: {e}"
    names_def = set()
    for node in ast.walk(tree):
        if isinstance(node, BANNED_NODES):
            return f"запрещено: {type(node).__name__} (без import/try/with/class)"
        if isinstance(node, ast.FunctionDef):
            names_def.add(node.name)
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            return f"запрещено имя {node.id}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return f"запрещён атрибут .{node.attr}"
            base = node.value
            if isinstance(base, ast.Name) and base.id == "np":
                if node.attr not in NP_OK:
                    return f"np.{node.attr} не в белом списке"
            elif isinstance(base, ast.Name) and base.id == "ctx":
                if node.attr not in CTX_OK:
                    return f"ctx.{node.attr} — нет такого в API"
            elif node.attr not in METH_OK and node.attr not in NP_OK:
                return f"метод .{node.attr} не в белом списке"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals",
                                "locals", "vars", "input", "breakpoint", "help", "dir", "type", "super", "memoryview"):
                return f"запрещён вызов {node.func.id}()"
    assigned = any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "feature" for t in n.targets)
                   for n in tree.body)
    if "feature" not in names_def and not assigned:
        return "нет функции feature(ctx)"
    return None


def _np_only_import(name, *args, **kw):
    """numpy внутри (например, ndarray.sum) лениво импортирует свои модули через __import__ текущего кадра.
    Разрешаем только numpy; из кода кандидата __import__ недоступен (имена с _ запрещены)."""
    if name.split(".")[0] == "numpy":
        return __import__(name, *args, **kw)
    raise ImportError(f"импорт {name} запрещён")


def load_feature(code):
    code = clean_code(code)
    err = check_code(code)
    if err:
        raise ValueError(err)
    g = {"__builtins__": {**BUILTINS_OK, "__import__": _np_only_import}, "np": np}
    exec(compile(code, "<candidate>", "exec"), g)
    return g["feature"]


# ====================================================================== контекст для признака
def _rsum(x, k):
    x = np.nan_to_num(np.asarray(x, float))
    k = int(k)
    c = np.cumsum(x)
    out = c.copy()
    if 0 < k < len(c):
        out[k:] = c[k:] - c[:-k]
    return out


def _lag(x, k):
    x = np.asarray(x, float)
    k = int(k)
    out = np.full_like(x, np.nan)
    if k == 0:
        return x.copy()
    if 0 < k < len(x):
        out[k:] = x[:-k]
    return out


def _ffill(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    idx = np.where(ok, np.arange(len(x)), -1)
    np.maximum.accumulate(idx, out=idx)
    return np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)


def _ewm(x, halflife):
    """Экспоненциальное среднее (только прошлое); NaN заменяются последним известным значением;
    halflife — в барах по 100 мс."""
    from scipy.signal import lfilter
    x = _ffill(x)
    a = 1 - 0.5 ** (1.0 / max(float(halflife), 1e-9))
    out = np.full(len(x), np.nan)
    ok = np.flatnonzero(np.isfinite(x))
    if len(ok):
        seg = x[ok[0]:]
        out[ok[0]:], _ = lfilter([a], [1, a - 1], seg, zi=[(1 - a) * seg[0]])
    return out


def _rmean(x, k):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    n = _rsum(ok.astype(float), k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, _rsum(np.where(ok, x, 0.0), k) / n, np.nan)


def _rstd(x, k):
    m = _rmean(x, k)
    m2 = _rmean(np.asarray(x, float) ** 2, k)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def _zscore(x, k):
    s = _rstd(x, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (np.asarray(x, float) - _rmean(x, k)) / s, np.nan)


def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(b) > 1e-12, a / b, np.nan)


class Ctx:
    """Данные одного инструмента за один день на сетке 100 мс (индекс 0 = 00:00:00 UTC, N = 864 000).
    Всё, что возвращается, — копии; cut — обрезка дня в момент T (для проверки причинности)."""

    def __init__(self, stage, day, target, cut=None):
        self._dir = os.path.join(stage, day)
        self.target = target
        self.markets = {"self": target, **ALIAS[target], **PERP}
        self._cut = cut
        self.n = N100 if cut is None else int(cut)

    def _m(self, m):
        m = "self" if m is None else m
        name = self.markets.get(m, m)
        if name is not None and name not in MARKETS:
            raise ValueError(f"нет рынка {m}; есть: {sorted(self.markets)}")
        return name

    def _arr(self, name, field, dtype=float):
        p = os.path.join(self._dir, f"{name}__{field}.npy")
        if name is None or not os.path.isfile(p):
            return np.full(self.n, np.nan) if dtype is float else np.zeros(self.n, bool)
        a = np.load(p, mmap_mode="r")[: self.n]
        return np.array(a, dtype=dtype)

    @property
    def symbol(self):
        """Имя перпа (то же, что ctx.target)."""
        return self.target

    @property
    def self(self):              # noqa: PLR0206 — LLM часто пишет ctx.bid(ctx.self)
        return "self"

    def has(self, m=None):
        """Есть ли такой рынок у этого инструмента (у SOL и PEPE нет USD1)."""
        return self._m(m) is not None

    def bid(self, m=None):
        return self._arr(self._m(m), "bid")

    def ask(self, m=None):
        return self._arr(self._m(m), "ask")

    def bidq(self, m=None):
        return self._arr(self._m(m), "bq")

    def askq(self, m=None):
        return self._arr(self._m(m), "aq")

    def fresh(self, m=None):
        return self._arr(self._m(m), "fresh", bool)

    def mid(self, m=None):
        return (self.bid(m) + self.ask(m)) / 2

    def logmid(self, m=None):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(self.mid(m))

    def spread_bps(self, m=None):
        b, a = self.bid(m), self.ask(m)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a - b) / ((a + b) / 2) * 1e4

    def trades(self, field, m=None):
        if field not in TRADE_F:
            raise ValueError(f"поле сделок {field}; есть: {TRADE_F}")
        name = self._m(m)
        if name not in TARGETS:
            raise ValueError("сделки есть только по 4 перпам (self, btc, eth, sol, pepe)")
        return self._arr(name, field)

    def book(self, side, m=None):
        """Объёмы стакана по корзинам (N × 11): корзина k — до BUCKETS_BP[k] б.п. от mid (0.5, 1, 1.5, 2, 10, …).
        Снимок раз в 500 мс, между снимками держится последний (только перпы)."""
        if side not in ("bid", "ask"):
            raise ValueError("side = 'bid' или 'ask'")
        name = self._m(m)
        if name not in TARGETS:
            raise ValueError("стакан есть только по 4 перпам")
        p = os.path.join(self._dir, f"{name}__book_{side}.npy")
        k = (self.n + STEP - 1) // STEP
        B = np.array(np.load(p, mmap_mode="r")[:k], float)
        return np.repeat(B, STEP, axis=0)[: self.n]

    rsum = staticmethod(_rsum)
    rmean = staticmethod(_rmean)
    rstd = staticmethod(_rstd)
    lag = staticmethod(_lag)
    ffill = staticmethod(_ffill)
    ewm = staticmethod(_ewm)
    zscore = staticmethod(_zscore)
    safe_div = staticmethod(_safe_div)


API_DOC = """ctx — данные одного перпа (ctx.target) за один день, сетка 100 мс, длина ctx.n (864 000), индекс 0 = 00:00 UTC.
ctx.target (= ctx.symbol) — имя перпа, например 'BTCUSDT_PERP'. Атрибута ctx.self нет как данных: цены берутся вызовами ниже.
Рынки m: None/'self' (сам перп), 'btc','eth','sol','pepe' (перпы), 'usd1','usdc','spot' (тот же коин в USD1/USDC/USDT-спот;
  у PEPE 'usdc' — это 1000PEPE/USDC перп; у SOL и PEPE 'usd1' нет: ctx.has('usd1') = False и всё NaN).
  ctx.bid(m), ctx.ask(m), ctx.bidq(m), ctx.askq(m) — лучшие цены и объёмы (протянуты вперёд), NaN где нет данных;
  ctx.fresh(m) — bool: котировка обновлялась не позже 1 с назад; ctx.mid(m), ctx.logmid(m), ctx.spread_bps(m).
  ctx.trades(field, m) — только перпы: 'buy_qty','sell_qty','buy_n','sell_n' (сумма за бар 100 мс, 0 если сделок нет),
    'buy_vwap','sell_vwap' (NaN если сделок нет).
  ctx.book('bid'|'ask', m) — только перпы: МАТРИЦА N×11 (не ряд! используйте B[:, k] или B[:, :4].sum(1)) объёмов в корзинах до 0.5,1,1.5,2,10,20,30,40,50,75,100 б.п.
    от mid (снимок раз в 500 мс).
Помощники (все причинные, k и halflife — в барах по 100 мс): ctx.rsum(x,k), ctx.rmean(x,k), ctx.rstd(x,k),
  ctx.zscore(x,k), ctx.lag(x,k), ctx.ffill(x), ctx.ewm(x,halflife) (NaN протягиваются), ctx.safe_div(a,b).
Вернуть: numpy-массив float длины ctx.n; NaN допустимы (будут 0 в модели). Значение в баре t — только по данным баров ≤ t.
ЭТО ВЕСЬ API. Других атрибутов нет (ctx.market, ctx.diff, ctx.is_pepe, ctx.age_*, ctx.mid_age_s и т.п. — ошибка):
всё остальное выводите сами из вызовов выше. У спота/USD1/USDC есть только котировки — ни сделок, ни стакана."""


# ====================================================================== подготовка данных
def prep(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cache import cached_names, load_day
    from features import BARS_PER_DAY, book_depth
    from features_v2 import trades_full_two_days
    from features_v3 import quotes_raw_two_days

    with open(a.weights) as f:
        wj = json.load(f)
    mem0 = wj["members"]
    mem = [re.sub(r"^int(\d+)_", r"val\1_", m) for m in mem0] if a.valid else list(mem0)
    sc = {}
    for m in mem:
        with open(os.path.join(a.results, f"{m}_predstd.json")) as f:
            sc[m] = json.load(f)
    yd = os.path.join(a.preds, "_y", TARGETS[0])
    alld = sorted(f[:-4] for f in os.listdir(yd) if f.endswith(".npy"))
    old = []
    sj = os.path.join(a.stage, "stage.json")
    if os.path.isfile(sj):                       # стенд уже есть: оставляем его дни и добавляем новые между ними
        with open(sj, encoding="utf-8") as f:
            old = [d for d in json.load(f)["days"] if d in alld]
    need = min(a.days, len(alld)) - len(old)
    if need > 0:                                 # добавляем по одному самый далёкий от уже выбранных день
        pos = {d: i for i, d in enumerate(alld)}
        chosen = [pos[d] for d in old]
        for _ in range(need):
            free = [i for i in range(len(alld)) if i not in chosen]
            if not free:
                break
            chosen.append(max(free, key=lambda i: (min(abs(i - c) for c in chosen) if chosen else i, -i)))
        days = sorted(alld[i] for i in chosen)
    elif old:
        days = old
    else:
        idx = np.unique(np.linspace(0, len(alld) - 1, min(a.days, len(alld))).round().astype(int))
        days = [alld[i] for i in idx]
    names = cached_names(a.cache_dir, a.block)
    if names is None:
        raise SystemExit(f"нет кэша {a.block} в {a.cache_dir}")
    os.makedirs(a.stage, exist_ok=True)
    t0 = time.time()
    for d in days:
        out = os.path.join(a.stage, d)
        if os.path.isfile(os.path.join(out, "done.json")):
            print(f"  {d}: уже есть")
            continue
        os.makedirs(out, exist_ok=True)
        qc = {}
        for m in MARKETS:
            b, k, bq, aq, fr = (x[BARS_PER_DAY:] for x in quotes_raw_two_days(a.data_dir, m, d, qc))
            for fld, x in (("bid", b), ("ask", k), ("bq", bq), ("aq", aq)):
                np.save(os.path.join(out, f"{m}__{fld}.npy"), x.astype(np.float32))
            np.save(os.path.join(out, f"{m}__fresh.npy"), fr.astype(bool))
            qc.clear()
        meta = {"day": d, "names": names, "targets": {}}
        for inst in TARGETS:
            t = trades_full_two_days(a.data_dir, inst, d)
            for fld in TRADE_F:
                np.save(os.path.join(out, f"{inst}__{fld}.npy"), t[fld][BARS_PER_DAY:].astype(np.float32))
            B, A = book_depth(a.data_dir, inst, d)
            np.save(os.path.join(out, f"{inst}__book_bid.npy"), B.astype(np.float32))
            np.save(os.path.join(out, f"{inst}__book_ask.npy"), A.astype(np.float32))
            got = load_day(a.cache_dir, a.block, inst, d)
            if got is None:
                raise SystemExit(f"нет кэша {a.block}: {inst} {d}")
            X, _, rows = got
            Y = np.load(os.path.join(a.preds, "_y", inst, f"{d}.npy")).astype(np.float64)
            if len(Y) != len(rows):
                raise SystemExit(f"{inst} {d}: строк в кэше {len(rows)}, в прогнозах {len(Y)}")
            P = np.zeros_like(Y)
            for m in mem:
                Pm = np.nan_to_num(np.load(os.path.join(a.preds, m, inst, f"{d}.npy")).astype(np.float64))
                for j, h in enumerate(HORIZONS):
                    s = sc[m].get(inst, {}).get(h)
                    if s:
                        P[:, j] += wj["weights"][inst][h][mem.index(m)] * Pm[:, j] / s
            np.save(os.path.join(out, f"{inst}__rows.npy"), rows.astype(np.int64))
            np.save(os.path.join(out, f"{inst}__y.npy"), Y.astype(np.float32))
            np.save(os.path.join(out, f"{inst}__p.npy"), P.astype(np.float32))
            sub = np.arange(0, len(rows), a.dup_every)
            np.save(os.path.join(out, f"{inst}__dupidx.npy"), sub.astype(np.int64))
            np.save(os.path.join(out, f"{inst}__X.npy"), np.nan_to_num(X[sub]).astype(np.float32))
            meta["targets"][inst] = {"rows": int(len(rows))}
        with open(os.path.join(out, "done.json"), "w") as f:
            json.dump(meta, f)
        print(f"  {d}: готово ({time.time() - t0:.0f} с)", flush=True)
    with open(os.path.join(a.stage, "stage.json"), "w") as f:
        json.dump({"days": days, "names": names, "weights": a.weights, "block": a.block}, f, ensure_ascii=False)
    print(f"стенд готов: {a.stage}, дней {len(days)}: {days[0]} … {days[-1]}")


# ====================================================================== оценка
def partial_corr(f, y, p):
    ok = np.isfinite(f) & np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 200:
        return np.nan
    f, y, p = f[ok], y[ok], p[ok]
    if f.std() == 0 or y.std() == 0:
        return np.nan
    c = np.corrcoef(np.vstack([f, y, p]))
    rfy, rfp, rpy = c[0, 1], c[0, 2], c[1, 2]
    den = math.sqrt(max((1 - rfp ** 2) * (1 - rpy ** 2), 1e-12))
    return float((rfy - rfp * rpy) / den)


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def alpha_for(n_trials):
    """Поправка на множественные проверки (в духе López de Prado, AFML: чем больше попыток, тем строже порог).
    Признак принимается, если значим ≥ 2 клеток из 12. При нулевой связи P(≥2 из 12) ≈ 66·α².
    Требуем, чтобы за все n_trials попыток ожидалось ≤ 1 ложного принятия: 66·α²·N ≤ 1 → α = 1/√(66·N), но не выше 5%."""
    n = max(int(n_trials or 1), 1)
    return float(min(0.05, 1.0 / math.sqrt(66.0 * n)))


def evaluate(code, stage=STAGE, accepted_dir=None, days=None, cuts=2, seed=0, n_trials=None, signs=None, min_inst=MIN_INST):
    """→ словарь с результатом. Исключения кода кандидата ловятся и возвращаются как ошибка."""
    res = {"status": "ok"}
    try:
        feat = load_feature(code)
    except Exception as e:                           # noqa: BLE001 — любой отказ песочницы = ошибка кандидата
        return {"status": "error", "verdict": "отклонён", "reason": f"код: {e}"[:400]}
    with open(os.path.join(stage, "stage.json")) as f:
        st = json.load(f)
    days = days or st["days"]
    names = st["names"]
    rng = np.random.default_rng(seed)
    pcs = {(i, h): [] for i in TARGETS for h in HORIZONS}
    dupF = {i: [] for i in TARGETS}
    dupX = {i: [] for i in TARGETS}
    accX = {i: [] for i in TARGETS}
    nan_share = []
    t0 = time.time()
    acc_names = []
    if accepted_dir and os.path.isdir(accepted_dir):
        acc_names = sorted(f[:-4] for f in os.listdir(accepted_dir) if f.endswith(".npz"))
    for di, d in enumerate(days):
        for inst in TARGETS:
            ctx = Ctx(stage, d, inst)
            try:
                with np.errstate(all="ignore"):
                    f = np.asarray(feat(ctx), dtype=float)
            except Exception as e:                   # noqa: BLE001
                return {"status": "error", "verdict": "отклонён", "reason": f"ошибка при расчёте ({SHORT[inst]} {d}): "
                        f"{type(e).__name__}: {e}"[:400]}
            if f.shape != (N100,):
                return {"status": "error", "verdict": "отклонён",
                        "reason": f"вернул форму {f.shape}, нужна ({N100},)"}
            f[~np.isfinite(f)] = np.nan
            # причинность: на первом дне для каждого инструмента (и ещё раз на последнем для BTC)
            if di == 0 or (di == len(days) - 1 and inst == TARGETS[0]):
                for _ in range(cuts if di == 0 else 1):
                    T = int(rng.integers(int(N100 * 0.2), int(N100 * 0.95)))
                    try:
                        with np.errstate(all="ignore"):
                            g = np.asarray(feat(Ctx(stage, d, inst, cut=T)), dtype=float)
                    except Exception as e:           # noqa: BLE001
                        return {"status": "error", "verdict": "отклонён",
                                "reason": f"падает на обрезанном дне (длина {T}): {type(e).__name__}: {e}"[:400]}
                    g = g.copy()
                    g[~np.isfinite(g)] = np.nan
                    if g.shape != (T,):
                        return {"status": "error", "verdict": "отклонён",
                                "reason": f"на обрезанном дне вернул форму {g.shape}, нужна ({T},) — длина = ctx.n"}
                    a_, b_ = f[:T], g
                    same = np.isclose(a_, b_, rtol=1e-9, atol=1e-12, equal_nan=True)
                    if not same.all():
                        k = int(np.argmin(same))
                        return {"status": "error", "verdict": "отклонён", "causal": False,
                                "reason": f"НЕ ПРИЧИННЫЙ: при обрезке дня в баре {T} значение в баре {k} изменилось "
                                          f"({a_[k]:.6g} → {b_[k]:.6g}) — признак смотрит в будущее или на весь день"}
            base = os.path.join(stage, d, inst)
            rows = np.load(base + "__rows.npy")
            Y = np.load(base + "__y.npy").astype(float)
            P = np.load(base + "__p.npy").astype(float)
            fr = f[np.minimum(rows * STEP, N100 - 1)]
            nan_share.append(float(np.mean(~np.isfinite(fr))))
            for j, h in enumerate(HORIZONS):
                pcs[(inst, h)].append(partial_corr(fr, Y[:, j], P[:, j]))
            sub = np.load(base + "__dupidx.npy")
            dupF[inst].append(np.nan_to_num(fr[sub]))
            dupX[inst].append(np.load(base + "__X.npy"))
            for an in acc_names:
                z = np.load(os.path.join(accepted_dir, an + ".npz"))
                key = f"{d}|{inst}"
                if key in z.files:
                    accX[inst].append((an, z[key]))
    res["seconds"] = round(time.time() - t0, 1)
    res["causal"] = True
    res["nan_share"] = float(np.mean(nan_share))
    if res["nan_share"] > 0.5:                     # раньше проверки на константу: всё-NaN выглядит как константа
        return {**res, "status": "error", "verdict": "отклонён",
                "reason": f"NaN в {res['nan_share']:.0%} точек (проверьте окна, ffill и деление на 0)"}
    # ---- дубль?
    best_c, best_n, best_r2, n_var = 0.0, "", 0.0, 0
    for inst in TARGETS:
        F = np.concatenate(dupF[inst])
        Xa = np.concatenate(dupX[inst])
        an_list = []
        byname = {}
        for an, v in accX[inst]:
            byname.setdefault(an, []).append(v)
        for an, vs in byname.items():
            v = np.concatenate(vs)
            if len(v) == len(F):
                Xa = np.column_stack([Xa, v])
                an_list.append("агент:" + an)
        allnames = np.array(names + an_list)
        if F.std() == 0:                         # константа у этого инструмента (например, нет рынка USD1)
            continue
        n_var += 1
        sd = Xa.std(0)
        keep = sd > 0
        Z = (Xa[:, keep] - Xa[:, keep].mean(0)) / sd[keep]
        fz = (F - F.mean()) / F.std()
        cor = Z.T @ fz / len(fz)
        k = int(np.argmax(np.abs(cor)))
        if abs(cor[k]) > abs(best_c):
            best_c, best_n = float(cor[k]), f"{allnames[keep][k]} ({SHORT[inst]})"
        m = min(len(fz), 60000)
        ii = np.random.default_rng(1).choice(len(fz), m, replace=False)
        A = np.column_stack([Z[ii], np.ones(m)])
        coef, *_ = np.linalg.lstsq(A, fz[ii], rcond=None)
        best_r2 = max(best_r2, float(1 - np.mean((fz[ii] - A @ coef) ** 2) / max(np.var(fz[ii]), 1e-12)))
    if n_var == 0:
        return {**res, "status": "error", "verdict": "отклонён", "reason": "признак — константа у всех инструментов (одно и то же значение во всех точках)"}
    worst = (best_c, best_n, best_r2)
    res["dup_corr"], res["dup_with"], res["dup_r2"] = worst
    # ---- польза: частная корреляция по дням в каждой клетке; значимость — t-тест по дням с порогом,
    # ужесточённым на число попыток агента (alpha_for), знак тот же хотя бы в 3/4 дней
    from scipy.stats import t as tdist
    alpha = alpha_for(n_trials)
    res["alpha"] = alpha
    cells = {}
    nsig, effects, wrong_sign = 0, [], 0
    for (inst, h), v in pcs.items():
        key = f"{SHORT[inst]}|{h}"
        v = np.array(v, float)
        vv = v[np.isfinite(v)]
        mu = float(np.mean(vv)) if len(vv) else np.nan
        lo, hi = boot(v, seed=7)
        same = float(np.mean(np.sign(vv) == np.sign(mu))) if len(vv) else 0.0
        pval = 1.0
        if len(vv) >= 3 and vv.std(ddof=1) > 0:
            tt = mu / (vv.std(ddof=1) / math.sqrt(len(vv)))
            pval = float(2 * tdist.sf(abs(tt), len(vv) - 1))
        sig = pval < alpha and same >= 0.75 and abs(mu) >= MIN_EFFECT / 2
        if sig and signs is not None and key in signs and np.sign(mu) != np.sign(signs[key]):
            sig, wrong_sign = False, wrong_sign + 1        # на проверке знак не совпал с найденным при отборе
        nsig += int(sig)
        effects.append(abs(mu) if np.isfinite(mu) else 0.0)
        cells[key] = [mu, lo, hi, same, pval, bool(sig)]
    res["wrong_sign"] = wrong_sign
    res["cells"] = cells
    res["score"] = float(np.mean(effects))
    res["best_cell"] = max(cells, key=lambda c: abs(cells[c][0]) if np.isfinite(cells[c][0]) else 0)
    res["best_effect"] = cells[res["best_cell"]][0]
    res["n_sig"] = nsig
    sig_inst = sorted({k.split("|")[0] for k, v in cells.items() if v[5]})
    res["sig_inst"] = sig_inst
    res["n_inst"] = len(sig_inst)
    if res["nan_share"] > 0.5:
        res["verdict"], res["reason"] = "отклонён", f"NaN в {res['nan_share']:.0%} точек"
    elif abs(res["dup_corr"]) > DUP_CORR or res["dup_r2"] > DUP_R2:
        res["verdict"] = "дубль"
        res["reason"] = f"повторяет наши признаки: corr {res['dup_corr']:+.2f} с {res['dup_with']}, R² {res['dup_r2']:.2f}"
    elif nsig >= MIN_SIG and abs(res["best_effect"]) >= MIN_EFFECT and len(sig_inst) < min_inst:
        res["verdict"] = "слабый"
        res["reason"] = (f"значим в {nsig} клетках, но только на {', '.join(sig_inst)} — нужно ≥ {min_inst} монет "
                         f"(закономерность одной монеты — скорее случайность)")
    elif nsig >= MIN_SIG and abs(res["best_effect"]) >= MIN_EFFECT:
        res["verdict"] = "принят"
        res["reason"] = (f"значим в {nsig} клетках на {len(sig_inst)} монетах ({', '.join(sig_inst)}; p < {alpha:.4f}), "
                         f"лучшая {res['best_cell']} {res['best_effect']:+.4f}")
    else:
        res["verdict"] = "слабый"
        res["reason"] = (f"значим в {nsig} клетках (нужно ≥ {MIN_SIG}: p < {alpha:.4f} с поправкой на {int(n_trials or 1)} попыток, "
                         f"тот же знак в ≥ 3/4 дней; эффект ≥ {MIN_EFFECT})")
    return res


def save_accepted(code, name, stage, accepted_dir):
    """Значения принятого признака в точках проверки на дубли — чтобы следующие кандидаты с ним сравнивались."""
    feat = load_feature(code)
    with open(os.path.join(stage, "stage.json")) as f:
        st = json.load(f)
    out = {}
    for d in st["days"]:
        for inst in TARGETS:
            base = os.path.join(stage, d, inst)
            rows = np.load(base + "__rows.npy")
            sub = np.load(base + "__dupidx.npy")
            with np.errstate(all="ignore"):
                f = np.asarray(feat(Ctx(stage, d, inst)), dtype=float)
            out[f"{d}|{inst}"] = np.nan_to_num(f[np.minimum(rows * STEP, N100 - 1)][sub]).astype(np.float32)
    os.makedirs(accepted_dir, exist_ok=True)
    np.savez(os.path.join(accepted_dir, name + ".npz"), **out)
    with open(os.path.join(accepted_dir, name + ".py"), "w", encoding="utf-8") as f:
        f.write(code)


def confirm(a):
    """Проверка принятых агентом признаков на днях валидации (стенд их не видел при отборе).
    Правило то же, плюс: значимые на валидации клетки должны иметь тот же знак, что при отборе."""
    files = sorted(f for f in os.listdir(a.accepted) if f.endswith(".py"))
    if not files:
        raise SystemExit(f"в {a.accepted} нет принятых признаков")
    internal = {}
    if os.path.isfile(a.log):
        with open(a.log, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    h = json.loads(line)
                    if h.get("result", {}).get("cells"):
                        internal[h["name"]] = h["result"]
    os.makedirs(a.confirmed, exist_ok=True)
    for f in os.listdir(a.confirmed):            # прошлый итог проверки — заменяем новым
        if f.endswith(".py"):
            os.remove(os.path.join(a.confirmed, f))
    rows, out = [], {}
    t0 = time.time()
    for fn in files:
        name = fn[:-3]
        with open(os.path.join(a.accepted, fn), encoding="utf-8") as f:
            code = f.read()
        ri = internal.get(name, {})
        signs = {k: v[0] for k, v in ri.get("cells", {}).items() if v and v[0] is not None and np.isfinite(v[0])}
        rv = evaluate(code, a.stage, None, n_trials=len(files), signs=signs or None, min_inst=1)
        ok1 = rv.get("verdict") == "принят"                      # прошёл на валидации
        ok = ok1 and rv.get("n_inst", 0) >= MIN_INST             # и на ≥ 2 монетах
        # средний эффект на валидации в клетках, значимых при отборе, с учётом знака отбора
        sig_i = [k for k, v in ri.get("cells", {}).items() if len(v) > 5 and v[5]] or list(signs)
        al = [rv["cells"][k][0] * np.sign(signs[k]) for k in sig_i if k in rv.get("cells", {}) and k in signs
              and np.isfinite(rv["cells"][k][0])]
        rv["aligned_effect"] = float(np.mean(al)) if al else float("nan")
        verdict = ("ПОДТВЕРЖДЁН" if ok else "только 1 монета" if ok1 else
                   "дубль" if rv.get("verdict") == "дубль" else "не подтвердился")
        rows.append((name, ri.get("n_sig"), ri.get("best_cell"), ri.get("best_effect"), rv.get("n_sig"), rv.get("best_cell"),
                     rv.get("best_effect"), rv["aligned_effect"], verdict, rv.get("reason", ""), rv.get("n_inst", 0)))
        out[name] = {"internal": {k: ri.get(k) for k in ("n_sig", "best_cell", "best_effect", "score")}, "valid": rv,
                     "verdict": verdict}
        if ok:
            with open(os.path.join(a.confirmed, fn), "w", encoding="utf-8") as f:
                f.write(code)
        print(f"  {name:40} {verdict:16} ({time.time() - t0:.0f} с)", flush=True)
    order = {"ПОДТВЕРЖДЁН": 0, "только 1 монета": 1}
    rows.sort(key=lambda r: (order.get(r[8], 2), -(r[7] if np.isfinite(r[7]) else -9)))
    nconf = sum(r[8] == "ПОДТВЕРЖДЁН" for r in rows)
    n1 = sum(r[8] in ("ПОДТВЕРЖДЁН", "только 1 монета") for r in rows)
    nlog = 0
    if os.path.isfile(a.log):
        with open(a.log, encoding="utf-8") as f:
            nlog = sum(1 for x in f if x.strip())
    funnel = ["ВОРОНКА ФИЛЬТРОВ:",
              f"  1. агент предложил признаков                               {nlog}",
              f"  2. стенд принял (причинный, не дубль, значим на днях отбора) {len(rows)}",
              f"  3. подтвердился на днях валидации (порог p < {alpha_for(len(files)):.4f})       {n1}",
              f"  4. из них значим хотя бы на {MIN_INST} монетах (AFML 11.5)             {nconf}   → блок v6", ""]
    lines = [f"Проверка принятых агентом признаков на {len(json.load(open(os.path.join(a.stage, 'stage.json')))['days'])} днях валидации "
             f"(при отборе стенд их не видел). Порог значимости с поправкой на {len(files)} признаков: p < {alpha_for(len(files)):.4f}.",
             f"Подтвердилось {nconf} из {len(rows)}.", ""] + funnel + [
             f"{'признак':40}{'отбор: клеток':>14}{'лучшая':>22}{'валид.: клеток':>15}{'монет':>6}{'лучшая':>22}{'эффект со знаком отбора':>25}  вердикт"]
    for r in rows:
        bi = f"{r[2]} {r[3]:+.4f}" if isinstance(r[3], (int, float)) else "-"
        bv = f"{r[5]} {r[6]:+.4f}" if isinstance(r[6], (int, float)) and np.isfinite(r[6]) else "-"
        lines.append(f"{r[0]:40}{str(r[1]):>14}{bi:>22}{str(r[4]):>15}{r[10]:>6}{bv:>22}{r[7]:+25.4f}  {r[8]}")
    lines += ["", "«эффект со знаком отбора» — средняя частная корреляция на валидации в клетках, значимых при отборе, "
              "умноженная на знак, найденный при отборе: > 0 — связь сохранилась, < 0 — развернулась.",
              f"Подтверждённые признаки скопированы в {a.confirmed} (кандидаты в блок признаков v6)."]
    with open(a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(a.report.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, default=float, indent=1)
    print("\n".join(lines))


EXAMPLES = {
    "ex_imb1": """def feature(ctx):
    b, a = ctx.bidq(), ctx.askq()
    return ctx.safe_div(b - a, b + a)
""",
    "ex_lookahead": """def feature(ctx):
    r = ctx.logmid()
    return (r - np.nanmean(r)) * 1e4
""",
    "ex_usd1_lead": """def feature(ctx):
    if not ctx.has('usd1'):
        return np.zeros(ctx.n)
    lm = ctx.ffill(ctx.logmid('usd1'))
    return (lm - ctx.lag(lm, 2)) * 1e4
""",
}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default=r"D:\hft\data")
    p.add_argument("--cache-dir", default=r"D:\hft\cache")
    p.add_argument("--preds", default=r"D:\hft\preds\internal")
    p.add_argument("--results", default="results")
    p.add_argument("--block", default="base+v2+v3+v4+v5")
    p.add_argument("--days", type=int, default=8)
    p.add_argument("--dup-every", type=int, default=6)
    p.add_argument("--stage", default=STAGE)
    p.add_argument("--valid", action="store_true", help="дни валидации: участники int* → val*, --preds D:\\hft\\preds\\valid")
    e = sp.add_parser("eval")
    e.add_argument("--code", required=True)
    e.add_argument("--json", required=True)
    e.add_argument("--stage", default=STAGE)
    e.add_argument("--accepted", default=r"D:\hft\agent\accepted")
    e.add_argument("--trials", type=int, default=1, help="сколько попыток уже сделано (поправка на множественные проверки)")
    c = sp.add_parser("accept")
    c.add_argument("--code", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--stage", default=STAGE)
    c.add_argument("--accepted", default=r"D:\hft\agent\accepted")
    r_ = sp.add_parser("reaccept")
    r_.add_argument("--stage", default=STAGE)
    r_.add_argument("--accepted", default=r"D:\hft\agent\accepted")
    v = sp.add_parser("confirm")
    v.add_argument("--stage", default=r"D:\hft\agent\stage_val")
    v.add_argument("--accepted", default=r"D:\hft\agent\accepted")
    v.add_argument("--confirmed", default=r"D:\hft\agent\confirmed")
    v.add_argument("--log", default=r"D:\hft\agent\log.jsonl")
    v.add_argument("--report", default=r"D:\hft\agent\confirm.txt")
    s = sp.add_parser("selftest")
    s.add_argument("--stage", default=STAGE)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a)
    elif a.cmd == "eval":
        with open(a.code, encoding="utf-8") as f:
            code = f.read()
        r = evaluate(code, a.stage, a.accepted, n_trials=a.trials)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, default=float)
    elif a.cmd == "confirm":
        confirm(a)
    elif a.cmd == "reaccept":            # пересчитать значения принятых признаков под текущие дни стенда (для проверки на дубли)
        fs = sorted(f for f in os.listdir(a.accepted) if f.endswith(".py")) if os.path.isdir(a.accepted) else []
        for fn in fs:
            with open(os.path.join(a.accepted, fn), encoding="utf-8") as f:
                try:
                    save_accepted(f.read(), fn[:-3], a.stage, a.accepted)
                except Exception as e:          # noqa: BLE001
                    print(f"  {fn}: {type(e).__name__}: {e}")
        print(f"пересчитано принятых признаков: {len(fs)}")
    elif a.cmd == "accept":
        with open(a.code, encoding="utf-8") as f:
            save_accepted(f.read(), a.name, a.stage, a.accepted)
    else:
        for nm, code in EXAMPLES.items():
            r = evaluate(code, a.stage)
            print(f"{nm:14} {r['verdict']:9} {r.get('reason', '')}  (score {r.get('score', float('nan')):.4f}, "
                  f"{r.get('seconds', 0)} с)")


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        try:
            s_.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError, OSError):
            pass
    main()
