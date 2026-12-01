"""autoresearch для gru4 по схеме А. Карпатого: языковая модель правит ТОЛЬКО файл сети, короткое обучение,
оставить или откатить. Всё остальное (данные, признаки, лосс, цикл обучения, метрика, дни оценки) неизменно.

Цикл:
  1. Модель получает program_gru.md (правила и цель — их пишем мы), текущий лучший файл сети и таблицу прошлых
     попыток; возвращает ИДЕЮ (одна строка) и новый файл целиком.
  2. Проверки до обучения: разбор кода (только torch/math/numpy, без файлов/сети/eval), затем check_net.py —
     причинность по времени, независимость дней, «куски = целое», скорость и память на видеокарте.
     Провал → модель получает текст ошибки и чинит (до --repairs раз).
  3. Попытка: gru4.py --research — 60 дней трейна, 3 эпохи, сид 0 (~20 мин), оценка по дням ранней остановки.
  4. Дни ранней остановки (25) делятся на A (чётные, 13) и B (нечётные, 12). Решения и всё, что видит модель, —
     только по A. B — ОГРАЖДЕНИЕ: модель его не видит никогда; в отчёте — прирост лучшей сети на B.
  5. Если A(сид 0) лучше лучшего на --min-gain — повтор с сидом 1; оставляем, если среднее двух сидов на A
     лучше среднего лучшего на --min-gain. Иначе — откат.
Состояние — <work>\\state.json: после отключения света запуск продолжает с того же места (теряется только
попытка, которая шла).

  py -3.13 autoresearch_gru.py --hours 10 --drop ...          (обычно через run_autoresearch.ps1)
  py -3.13 autoresearch_gru.py --report                       таблица и итог без запуска

Ключи — только из переменных окружения: OPENROUTER_API_KEY, GEMINI_API_KEY, GROQ_API_KEY (в файлы не пишутся).
"""
import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- языковые модели
PROVIDERS = {
    "openrouter": {"url": "https://openrouter.ai/api/v1/chat/completions", "env": "OPENROUTER_API_KEY",
                   "models_env": "AR_OPENROUTER_MODELS",
                   "prefer": ["deepseek/deepseek-v4-flash", "qwen/qwen3-coder", "qwen/qwen3.5", "qwen/qwen3-235b",
                              "moonshotai/kimi-k2", "deepseek/deepseek-v4"]},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "env": "GEMINI_API_KEY",
               "models_env": "AR_GEMINI_MODELS", "prefer": []},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "env": "GROQ_API_KEY",
             "models_env": "AR_GROQ_MODELS",
             "prefer": ["openai/gpt-oss-120b", "moonshotai/kimi-k2", "qwen/qwen3-32b", "llama-3.3-70b"]},
}
BAD_WORDS = ("image", "tts", "audio", "live", "embed", "vision", "guard", "whisper", "veo", "imagen", "native",
             "compound", "playai", "safeguard", "thinking-exp")


def _get_json(url, key, timeout=60):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key, "User-Agent": "hft-autoresearch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def discover(p, log):
    P = PROVIDERS[p]
    env = [m.strip() for m in os.environ.get(P["models_env"], "").split(",") if m.strip()]
    if env:
        return env
    url = P["url"].rsplit("/chat/completions", 1)[0] + "/models"
    try:
        ids = [m.get("id", "") for m in _get_json(url, os.environ[P["env"]]).get("data", [])]
    except Exception as e:                                       # noqa: BLE001
        log(f"  {p}: список моделей не получен ({type(e).__name__}: {str(e)[:120]})")
        return []
    ids = [i.split("models/", 1)[-1] for i in ids if i and not any(b in i.lower() for b in BAD_WORDS)]
    if p == "gemini":
        fl = [i for i in ids if "flash" in i.lower() or "pro" in i.lower()]

        def ver(i):
            m = re.search(r"(\d+(?:\.\d+)?)", i)
            return float(m.group(1)) if m else 0.0
        fl.sort(key=lambda i: (("pro" in i.lower()) * 2 + ("lite" in i.lower()), -ver(i), "exp" in i.lower(), len(i)))
        return fl[:3]
    ids = [i for i in ids if ":batch" not in i]
    out, fam = [], set()
    for pref in P["prefer"]:                      # по одной модели на семейство (deepseek, qwen, kimi): разнообразие
        f = pref.split("/")[0]
        if f in fam:
            continue
        hit = sorted((i for i in ids if i.startswith(pref) and ":free" not in i), key=len)
        if hit:
            out.append(hit[0])
            fam.add(f)
    if p == "openrouter":                         # бесплатные варианты — в конец (кончатся деньги → на них)
        for pref in P["prefer"]:
            out += [i for i in ids if i.startswith(pref) and ":free" in i and i not in out][:1]
    return out[:6]


class LLM:
    def __init__(self, order, log):
        self.log = log
        self.models = []
        for p in order:
            if p not in PROVIDERS:
                raise SystemExit(f"неизвестный провайдер {p} (есть: {', '.join(PROVIDERS)})")
            if not os.environ.get(PROVIDERS[p]["env"]):
                log(f"  {p}: нет ключа {PROVIDERS[p]['env']} — пропускаю")
                continue
            ms = discover(p, log)
            log(f"  {p}: модели {', '.join(ms) if ms else '— нет подходящих'}")
            self.models += [(p, m) for m in ms]
        if not self.models:
            raise SystemExit("нет ни одной доступной языковой модели: задайте OPENROUTER_API_KEY, GEMINI_API_KEY или GROQ_API_KEY")
        self.cool, self.dead, self.maxtok = {}, set(), {}
        self.deadline = float("inf")
        self.calls = 0

    def chat(self, messages, start=0, max_tokens=9000):
        """Перебирает модели (с --rotate начиная с номера start); на паузах лимитов ждёт. → (текст, модель) или (None, причина)."""
        n = len(self.models)
        while True:
            for k in range(n):
                p, m = self.models[(start + k) % n]
                key = (p, m)
                if key in self.dead or self.cool.get(key, 0) > time.time():
                    continue
                q = {"model": m, "messages": messages, "temperature": 0.7, "max_tokens": self.maxtok.get(key, max_tokens)}
                if "gpt-oss" in m:
                    q["reasoning_effort"] = "medium"
                elif p == "gemini":
                    q["reasoning_effort"] = "low"
                hdr = {"Content-Type": "application/json", "User-Agent": "hft-autoresearch/1.0",
                       "Authorization": "Bearer " + os.environ[PROVIDERS[p]["env"]]}
                if p == "openrouter":
                    hdr["X-Title"] = "hft-autoresearch"
                req = urllib.request.Request(PROVIDERS[p]["url"], data=json.dumps(q).encode(), method="POST", headers=hdr)
                try:
                    with urllib.request.urlopen(req, timeout=300) as r:
                        js = json.loads(r.read().decode("utf-8"))
                    self.calls += 1
                    if "error" in js:
                        raise RuntimeError(str(js["error"])[:200])
                    txt = js["choices"][0]["message"].get("content") or ""
                    if txt.strip():
                        return txt, f"{p}:{m}"
                    self.cool[key] = time.time() + 60
                    self.log(f"    {p}:{m} вернул пустой ответ")
                except urllib.error.HTTPError as e:
                    msg = e.read().decode("utf-8", "replace")[:300]
                    low = msg.lower()
                    if e.code in (401, 402, 403):
                        self.dead.add(key)
                        why = {401: "ключ неверный", 402: "кончились деньги на счёте", 403: "доступ запрещён"}[e.code]
                        self.log(f"    {p}:{m}: {why} ({e.code}) — больше не пробую. {msg[:150]}")
                    elif "too large" in low or "context_length" in low or ("maximum" in low and "token" in low):
                        if self.maxtok.get(key, max_tokens) > 5000:
                            self.maxtok[key] = 5000
                            self.log(f"    {p}:{m}: запрос велик для лимита — прошу ответ короче (5000 токенов)")
                        else:
                            self.dead.add(key)
                            self.log(f"    {p}:{m}: запрос велик для лимита этой модели — пропускаю")
                    elif e.code == 404 or (e.code == 400 and "model" in low):
                        self.dead.add(key)
                        self.log(f"    {p}:{m}: модели нет ({e.code}) — пропускаю")
                    else:
                        wait = 90 if e.code == 429 else 30
                        mw = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
                        if mw:
                            wait = int(mw.group(1) or 0) * 3600 + int(mw.group(2) or 0) * 60 + float(mw.group(3)) + 2
                        elif "quota" in low or "per day" in low:
                            wait = 3 * 3600
                        self.cool[key] = time.time() + wait
                        self.log(f"    {p}:{m}: HTTP {e.code} — пауза {wait:.0f} с. {msg[:150]}")
                except Exception as e:                           # noqa: BLE001 — сеть, таймаут
                    self.cool[key] = time.time() + 60
                    self.log(f"    {p}:{m}: {type(e).__name__}: {str(e)[:150]}")
            alive = [k for k in self.models if k not in self.dead]
            if not alive:
                return None, "все модели недоступны"
            wait = max(5.0, min(self.cool.get(k, 0) for k in alive) - time.time())
            if time.time() + wait > self.deadline:
                return None, "время вышло, пока модели на паузе лимитов"
            if wait > 60:
                self.log(f"    все модели на паузе — жду {wait / 60:.0f} мин")
            time.sleep(wait + 1)


# ---------------------------------------------------------------- проверка кода (без запуска)
ALLOWED_IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "math", "numpy"}
BAN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint",
             "setattr", "delattr", "exit", "quit", "help", "memoryview"}
BAN_ATTRS = {"load", "save", "system", "popen", "hub", "spawn", "fork", "remove", "unlink", "rmtree",
             "BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm", "LazyBatchNorm1d", "InstanceNorm1d",
             "InstanceNorm2d", "LazyInstanceNorm1d", "GroupNorm", "batch_norm", "instance_norm", "group_norm",
             "manual_seed", "set_default_dtype", "set_grad_enabled", "compile"}


def static_check(code):
    """'' — годится; иначе текст ошибки для модели."""
    if len(code) > 30000:
        return f"the file is too long ({len(code)} chars, limit 30000)"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name not in ALLOWED_IMPORTS:
                    return f"import {al.name} is not allowed (only {', '.join(sorted(ALLOWED_IMPORTS))})"
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS:
                return f"from {node.module} import ... is not allowed"
            for al in node.names:
                if al.name in BAN_ATTRS or al.name == "*":
                    return f"from {node.module} import {al.name} is not allowed"
        elif isinstance(node, ast.Name) and node.id in BAN_NAMES:
            return f"{node.id} is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                return f"attribute {node.attr} is not allowed"
            if node.attr in BAN_ATTRS:
                return f".{node.attr} is not allowed" + (
                    " (batch/instance/group normalisation mixes time steps or days; use LayerNorm over features)"
                    if "norm" in node.attr.lower() else "")
    mk = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_net"]
    if not mk:
        return "no top-level function make_net"
    if len(mk[0].args.args) < 7:
        return "make_net must take (nfeat, hidden, layers, cross, cross_pos, heads, edges)"
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HP" for t in n.targets):
            try:
                v = ast.literal_eval(n.value)
            except ValueError:
                return "HP must be a literal dict"
            if not isinstance(v, dict):
                return "HP must be a dict"
    return ""


def parse_reply(txt):
    mi = re.search(r"IDEA\s*\**\s*:\s*\**\s*(.+)", txt)
    idea = (mi.group(1).strip(" *") if mi else "")[:300]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", txt, flags=re.S)
    blocks = [b for b in blocks if "def make_net" in b]
    code = max(blocks, key=len).strip() + "\n" if blocks else None
    return idea, code


# ---------------------------------------------------------------- оценка
def subset_score(cells, idx):
    arr = np.array([[[np.nan if v is None else v for v in r] for r in d] for d in cells], float)[idx]
    with np.errstate(all="ignore"):
        per = np.nanmean(arr, 0)                     # (4, 3) среднее по дням
    return float(np.nanmean(per))


class EnsEval:
    """Прирост АНСАМБЛЯ от новой сети (цель агента с 25.11, --objective ens).
    Ансамбль (веса results\\ens35_weights.json, прогнозы участников в D:\\hft\\preds\\internal на каждой 5-й точке)
    на днях ранней остановки + прогноз сети-кандидата → смесь E + c·P (P приведён к размаху E по ячейке).
    c — свой на каждый горизонт, выбирается по дням A; прирост = SCORE(смеси) − SCORE(ансамбля) на днях A и B
    (на B — с тем же c, выбранным по A). Корреляции через моменты: любой c считается мгновенно."""
    CS = np.round(np.arange(0, 1.501, 0.05), 2)

    def __init__(self, wpath, preds_dir, results, days, log, drop=()):
        from common import HORIZONS, TARGET_INSTRUMENTS
        wj = json.load(open(wpath, encoding="utf-8"))
        mem, Wt = wj["members"], wj["weights"]
        keep = [k for k, m in enumerate(mem) if m not in drop]
        if drop:
            log(f"  из ансамбля убраны (их место занимает сеть агента): {', '.join(m for m in mem if m in drop)}")
        Wt = {i: {h: [w[k] for k in keep] for h, w in hs.items()} for i, hs in Wt.items()}
        mem = [mem[k] for k in keep]
        scale = {}
        for m in mem:
            sp = os.path.join(results, f"{m}_predstd.json")
            if not os.path.isfile(sp):
                raise SystemExit(f"нет {sp}")
            scale[m] = json.load(open(sp))
        self.days = list(days)
        self.E, self.Y = {}, {}
        for di, d in enumerate(days):
            for q, inst in enumerate(TARGET_INSTRUMENTS):
                yp = os.path.join(preds_dir, "_y", inst, f"{d}.npy")
                if not os.path.isfile(yp):
                    continue
                Y = np.load(yp).astype(np.float64)
                e = np.zeros(Y.shape)
                for k, m in enumerate(mem):
                    pp = os.path.join(preds_dir, m, inst, f"{d}.npy")
                    if not os.path.isfile(pp):
                        raise SystemExit(f"нет прогноза {m} {inst} {d} в {preds_dir}")
                    P = np.nan_to_num(np.load(pp).astype(np.float64))
                    for j, h in enumerate(HORIZONS):
                        w, sc = Wt[inst][h][k], scale[m].get(inst, {}).get(h)
                        if w > 0 and sc:
                            e[:, j] += w * P[:, j] / sc
                self.E[(di, q)], self.Y[(di, q)] = e, Y
        log(f"  ансамбль {os.path.basename(wpath)} ({len(mem)} моделей) на {len(days)} днях ранней остановки загружен")

    def gain(self, P, pdays):
        """P (D, 4, T5, 3) прогноз кандидата на тех же днях → (прирост A, прирост B, c по горизонтам, SCORE ансамбля A)."""
        if list(pdays) != self.days:
            raise RuntimeError("дни прогноза кандидата не совпадают с днями ансамбля")
        D = len(self.days)
        mom = np.full((D, 4, 3, 6), np.nan)            # vEE vPP cEP cEY cPY vYY
        for (di, q), e in self.E.items():
            y, p = self.Y[(di, q)], P[di, q].astype(np.float64)
            for j in range(3):
                ok = np.isfinite(y[:, j]) & np.isfinite(p[:, j])
                if ok.sum() < 100:
                    continue
                ee, pp, yy = (v[ok, j] - v[ok, j].mean() for v in (e, p, y))
                mom[di, q, j] = [ee @ ee, pp @ pp, ee @ pp, ee @ yy, pp @ yy, yy @ yy]
        A, B = list(range(0, D, 2)), list(range(1, D, 2))
        with np.errstate(all="ignore"):
            k = np.sqrt(np.nanmean(mom[A, :, :, 0], 0) / np.nanmean(mom[A, :, :, 1], 0))     # (4, 3) P → размах E
            vEE, vPP, cEP, cEY, cPY, vYY = (mom[..., i] for i in range(6))
            vPP, cEP, cPY = vPP * k ** 2, cEP * k, cPY * k

            def score(c, idx):                               # c (3,) → SCORE по ячейкам (среднее по дням, затем по 12)
                cc = c[None, None, :]
                r = (cEY + cc * cPY) / np.sqrt((vEE + 2 * cc * cEP + cc ** 2 * vPP) * vYY)
                return np.nanmean(np.nanmean(r[idx], 0))

            def per_h(c, idx, j):
                r = (cEY[..., j] + c * cPY[..., j]) / np.sqrt((vEE[..., j] + 2 * c * cEP[..., j] + c ** 2 * vPP[..., j]) * vYY[..., j])
                return np.nanmean(np.nanmean(r[idx], 0))
            best_c = np.array([max(self.CS, key=lambda c: per_h(c, A, j)) for j in range(3)])
            z = np.zeros(3)
            return (float(score(best_c, A) - score(z, A)), float(score(best_c, B) - score(z, B)),
                    best_c.tolist(), float(score(z, A)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=10.0, help="не начинать попытку, которая не успеет до этого срока")
    ap.add_argument("--rounds", type=int, default=60, help="предел числа предложений модели")
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--min-gain", type=float, default=None, help="порог; по умолчанию 0.0002 (ens) / 0.0005 (single)")
    ap.add_argument("--repairs", type=int, default=2, help="сколько раз модель может починить отклонённый файл")
    ap.add_argument("--max-slow", type=float, default=2.5, help="во сколько раз шаг может быть медленнее исходной сети")
    ap.add_argument("--providers", default="openrouter,gemini,groq")
    ap.add_argument("--rotate", action="store_true", help="чередовать модели по попыткам (разнообразие идей)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--drop", nargs="*", default=None)
    ap.add_argument("--work", default="", help=r"по умолчанию D:\hft\autoresearch_ens (ens) / D:\hft\autoresearch (single)")
    ap.add_argument("--trial-timeout", type=int, default=75 * 60)
    ap.add_argument("--pilot", action="store_true", help="перед началом: мини-попытка исходной сети (5 дней, 1 эпоха)")
    ap.add_argument("--report", action="store_true", help="только напечатать таблицу и итог")
    ap.add_argument("--max-score", type=float, default=0.35,
                    help="выше — невозможно на этих данных (лучшее у всех ~0.26): считаем утечкой и отклоняем")
    ap.add_argument("--no-critic", action="store_true", help="без агента-критика")
    ap.add_argument("--objective", choices=["ens", "single"], default="ens",
                    help="ens — прирост ансамбля --ens-weights от добавления сети (по умолчанию); single — качество одной сети")
    ap.add_argument("--ens-weights", default=r"results\ens35_weights.json")
    ap.add_argument("--ens-drop", default="int21_gru4o6,int21_gru4e5,int21_gru4v7,int21_gru4o6s45",
                    help="участники ансамбля, место которых занимает сеть агента (семейство gru4). Без этого короткая "
                         "сеть рядом с тремя полными gru4 даёт ровно 0 — агенту не по чему учиться (26.11)")
    ap.add_argument("--preds-int", default=r"D:\hft\preds\internal")
    ap.add_argument("--base-net", default=r"nets\base.py", help="исходная сеть (28.11: nets\\tfm_base.py — GRU + трансформер)")
    ap.add_argument("--program", default="program_gru.md", help="правила для модели (28.11: program_tfm.md)")
    a = ap.parse_args()
    if a.min_gain is None:
        a.min_gain = 0.0002 if a.objective == "ens" else 0.0005
    if not a.work:
        a.work = r"D:\hft\autoresearch_ens2" if a.objective == "ens" else r"D:\hft\autoresearch"

    W = a.work
    for sub in ("nets", "logs", "trials"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    logp = os.path.join(W, "log.txt")

    def log(s):
        print(s, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    stp = os.path.join(W, "state.json")
    state = json.load(open(stp, encoding="utf-8")) if os.path.isfile(stp) else {"n": 0, "trials": [], "best": None, "base": None}

    def save():
        tmp = stp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, stp)

    def repair():
        """Попытки с невозможной оценкой — утечка (25.11: TCN смотрела вперёд, 0.876 → 0.992). Лучшая — последняя
        честно оставленная; её файл снова становится best.py."""
        bad = 0
        for t in state["trials"]:
            sc = max(v for v in (t.get("A0"), t.get("Amean"), t.get("S0"), 0.0) if v is not None)
            if sc > a.max_score and t["status"] != "утечка":
                t["status"], bad = "утечка", bad + 1
                t["error"] = (f"LEAK: score {sc:.3f} is impossible on this data (the best anyone gets is ~0.26); "
                              f"the network sees the future")
        if state["base"] is None:
            return
        best = state["base"]
        for t in state["trials"]:
            if t["status"] == "оставлена":
                best = t
        if bad or (state["best"] or {}).get("n") != best["n"]:
            state["best"] = dict(best)
            shutil.copy(best["file"], os.path.join(W, "best.py"))
            save()
            log(f"  помечено как утечка: {bad} попыток; лучшая теперь — попытка {best['n']} ({best['file']})")

    repair()
    if a.report:
        report(state, W, log, a)
        return

    prog = os.path.join(W, "program_gru.md")          # правила — копия в рабочей папке, её можно править руками
    src = os.path.join(HERE, a.program)
    if os.path.isfile(prog) and open(prog, encoding="utf-8").read() != open(src, encoding="utf-8").read():
        shutil.copy(prog, prog + ".prev")              # новая версия правил из архива; прежняя — рядом
        log(f"  правила обновлены из архива (прежние — {prog}.prev)")
    if not os.path.isfile(prog) or open(prog, encoding="utf-8").read() != open(src, encoding="utf-8").read():
        shutil.copy(src, prog)
    program = open(prog, encoding="utf-8").read()
    z = np.load(os.path.join("results", "gru3_norm.npz"), allow_pickle=True)
    nfeat = len(z["feats"])
    t_start = time.time()
    deadline = t_start + a.hours * 3600
    log(f"\n=== autoresearch gru4 {time.strftime('%d.%m %H:%M')}: признаков {nfeat}, трейн {a.train_days} дн., "
        f"{a.epochs} эп., порог {a.min_gain}, до {time.strftime('%H:%M', time.localtime(deadline))}")
    llm = LLM([p.strip() for p in a.providers.split(",") if p.strip()], log)
    llm.deadline = deadline
    txt, who = llm.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=1500)
    if txt is None:
        raise SystemExit(f"языковая модель не отвечает: {who}")
    log(f"  связь с моделью есть: {who}")

    def check(path):
        cmd = [sys.executable, os.path.join(HERE, "check_net.py"), "--net-file", path, "--nfeat", str(nfeat)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "the check took longer than 10 minutes (network too slow?)"}
        lines = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
        if not lines:
            return {"ok": False, "error": ("check crashed: " + (r.stderr or r.stdout)[-600:]).strip()}
        return json.loads(lines[-1])

    def trial(tag, path, seed, days=None, epochs=None):
        cmd = [sys.executable, os.path.join(HERE, "gru4.py"), "--stage", "int", "--research",
               "--train-days", str(days or a.train_days), "--seeds", str(seed), "--epochs", str(epochs or a.epochs),
               "--tag", tag, "--net-file", path, "--workers", str(a.workers), "--cross", "attn", "--cross-pos", "end",
               "--ple-bins", "32", "--hidden", "128", "--lr", "0.0004", "--chunk", "200", "--layers", "2", "--heads", "4"]
        if a.drop:
            cmd += ["--drop"] + a.drop
        lp = os.path.join(W, "logs", f"{tag}.txt")
        t0 = time.time()
        try:
            with open(lp, "w", encoding="utf-8") as f:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.trial_timeout, check=False)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        mins = (time.time() - t0) / 60
        rp = os.path.join("results", f"{tag}_research.json")
        if code == 0 and os.path.isfile(rp):
            shutil.move(rp, os.path.join(W, "trials", f"{tag}.json"))
            lg = os.path.join("results", f"{tag}_research_log.txt")
            if os.path.isfile(lg):
                os.remove(lg)
            res = json.load(open(os.path.join(W, "trials", f"{tag}.json"), encoding="utf-8"))
            if not res.get("finite", True):
                return None, mins, "the forecast contains NaN/inf after training"
            pp = os.path.join("results", f"{tag}_research_preds.npz")
            if a.objective == "ens":
                if not os.path.isfile(pp):
                    return None, mins, "no saved predictions (old gru4.py?)"
                if ens[0] is None:
                    ens[0] = EnsEval(a.ens_weights, a.preds_int, "results", res["days"], log,
                                     [m.strip() for m in a.ens_drop.split(",") if m.strip()])
                with np.load(pp) as z:                 # with — иначе Windows держит файл открытым и не даёт удалить
                    Pz, dz = z["P"], [str(d) for d in z["days"]]
                gA, gB, cs, e0 = ens[0].gain(Pz, dz)
                res["ens"] = {"gA": gA, "gB": gB, "c": cs, "ensA": e0}
                with open(os.path.join(W, "trials", f"{tag}.json"), "w", encoding="utf-8") as f:
                    json.dump(res, f)
            if os.path.isfile(pp):
                try:
                    os.remove(pp)
                except OSError:
                    pass
            return res, mins, ""
        tail = open(lp, encoding="utf-8", errors="replace").read().strip().splitlines()[-12:]
        err = ("training took longer than the time limit" if code == "timeout" else
               f"training crashed (exit code {code}): " + " / ".join(tail)[-700:])
        return None, mins, err

    ens = [None]

    def scores(res):
        """→ (оценка на A, на B): прирост ансамбля (ens) или качество одной сети (single)."""
        if a.objective == "ens":
            return res["ens"]["gA"], res["ens"]["gB"]
        D = len(res["cells"])
        return subset_score(res["cells"], list(range(0, D, 2))), subset_score(res["cells"], list(range(1, D, 2)))

    def single(res):
        D = len(res["cells"])
        return subset_score(res["cells"], list(range(0, D, 2)))

    # ---------------- 0. исходная сеть: проверка (+ пилот), два сида
    base_src = os.path.join(HERE, a.base_net)
    base_path = os.path.join(W, "nets", "000_base.py")
    if not os.path.isfile(base_path):
        shutil.copy(base_src, base_path)
    if state["base"] is None:
        ck = check(base_path)
        if not ck.get("ok"):
            raise SystemExit(f"исходная сеть не прошла проверку: {ck.get('error')}")
        log(f"  исходная сеть: проверка пройдена, параметров {ck['params']:,}, шаг {ck.get('ms_step') or 0:.0f} мс, "
            f"видеопамять {ck.get('gpu_gb')} ГБ")
        if a.pilot:
            log(f"--- пилот: исходная сеть, 5 дней, 1 эпоха  {time.strftime('%H:%M')}")
            res, mins, err = trial("ar_pilot", base_path, 0, days=5, epochs=1)
            if res is None:
                raise SystemExit(f"ПИЛОТ НЕ ПРОШЁЛ: {err}\nсм. {os.path.join(W, 'logs', 'ar_pilot.txt')}")
            log(f"    ПИЛОТ ОК: оценка {res['score_all']:.4f} за {mins:.0f} мин (цепочка работает)")
        rs = []
        for sd in (0, 1):
            log(f"--- исходная сеть, сид {sd}  {time.strftime('%H:%M')}")
            res, mins, err = trial(f"ar_000_s{sd}", base_path, sd)
            if res is None:
                raise SystemExit(f"исходная сеть не обучилась: {err}")
            A, B = scores(res)
            log(f"    {'прирост ансамбля' if a.objective == 'ens' else 'A'} {A:+.4f}  (одна сеть A {single(res):.4f}, "
                f"{mins:.0f} мин)" + (f"; ансамбль один на A {res['ens']['ensA']:.4f}, доля по горизонтам {res['ens']['c']}"
                                      if a.objective == "ens" else ""))
            rs.append((A, B, mins, res))
        rec = {"n": 0, "tag": "ar_000", "file": base_path, "idea": ("base network (gru4o6 + one causal transformer block: attention over the last 64 steps)"
                                                       if "tfm" in a.base_net else
                                                       "base network (gru4o6: GRU 2x128, cross-asset attention, PLE 32 bins)"),
               "model": "", "status": "база", "A0": rs[0][0], "A1": rs[1][0], "Amean": (rs[0][0] + rs[1][0]) / 2,
               "B": (rs[0][1] + rs[1][1]) / 2, "min": rs[0][2], "params": ck["params"], "ms_step": ck.get("ms_step"),
               "chunk": ck.get("chunk", 200), "dA": 0.0, "error": ""}
        state["base"] = rec
        state["best"] = dict(rec)
        state["trials"].append(rec)
        save()
        log(f"  исходная сеть: A сид0 {rs[0][0]:.4f}, сид1 {rs[1][0]:.4f} — разброс сидов {abs(rs[0][0] - rs[1][0]):.4f} "
            f"(порог {a.min_gain})")
    base = state["base"]
    est = base["min"] * 1.1
    base_rate = (base.get("ms_step") or 0) / max(1, base.get("chunk") or 200)

    # ---------------- 1. цикл
    r = 0
    while r < a.rounds:
        if time.time() + est * 60 > deadline:
            log(f"  до срока меньше одной попытки (~{est:.0f} мин) — заканчиваю")
            break
        best = state["best"]
        n = state["n"] + 1
        tag = f"ar_{n:03d}"
        path = os.path.join(W, "nets", f"{n:03d}.py")
        user = prompt(state, best, a)
        msgs = [{"role": "system", "content": program}, {"role": "user", "content": user}]
        idea, err, who, ck = "", "", "", {}
        log(f"--- попытка {n}  {time.strftime('%H:%M')}")
        for attempt in range(a.repairs + 1):
            txt, who = llm.chat(msgs, start=(r if a.rotate else 0))
            if txt is None:
                log(f"  языковые модели недоступны ({who}) — заканчиваю")
                report(state, W, log, a)
                return
            idea2, code = parse_reply(txt)
            idea = idea2 or idea
            if code is None:
                err = "no ```python block with def make_net in the answer"
            else:
                err = static_check(code)
                if not err:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(code)
                    ck = check(path)
                    err = "" if ck.get("ok") else ck.get("error", "check failed")
                    if not err and base_rate and ck.get("ms_step"):
                        slow = (ck["ms_step"] / max(1, ck.get("chunk") or 200)) / base_rate
                        if slow > a.max_slow:
                            err = (f"too slow: a training step costs {slow:.1f}x the base network per time step "
                                   f"(limit {a.max_slow}x). Make it lighter.")
            if not err:
                break
            log(f"    [{who}] отклонено: {err[:200]}")
            msgs += [{"role": "assistant", "content": txt[:15000]},
                     {"role": "user", "content": f"The file was rejected by the automatic check:\n{err}\n"
                                                 f"Fix the problem (keep the idea if possible) and return IDEA and the FULL file again."}]
        rec = {"n": n, "tag": tag, "file": path, "idea": idea, "model": who, "A0": None, "A1": None, "Amean": None,
               "B": None, "min": 0.0, "params": ck.get("params"), "ms_step": ck.get("ms_step"), "chunk": ck.get("chunk"),
               "dA": None, "error": ""}
        state["n"] = n
        r += 1
        if err:
            rec.update(status="не прошла проверку", error=err[:300])
            state["trials"].append(rec)
            save()
            continue
        log(f"    [{who}] {idea[:160]}")
        res, mins, terr = trial(f"{tag}_s0", path, 0)
        rec["min"] = mins
        if res is None:
            rec.update(status="упала", error=terr[:400])
            log(f"    упала: {terr[:200]}")
            state["trials"].append(rec)
            save()
            continue
        A0, B0 = scores(res)
        rec.update(A0=A0, dA=A0 - best["A0"], S0=single(res))
        hi = max(A0, res["score_all"], rec["S0"])
        if hi > a.max_score:
            rec.update(status="утечка", B=B0, error=(f"LEAK: score {hi:.3f} is impossible on this data (best ~0.26): "
                                                    f"the network sees the future although the check passed. "
                                                    f"Never use this construction again."))
            log(f"    УТЕЧКА: оценка {hi:.3f} невозможна — отклонено (проверка её не увидела; файл {path})")
            state["trials"].append(rec)
            save()
            continue
        line = (f"    {'прирост ансамбля' if a.objective == 'ens' else 'A'} {A0:+.4f} ({A0 - best['A0']:+.4f} к лучшей, сид 0; "
                f"одна сеть {single(res):.4f}), {mins:.0f} мин")
        if A0 > best["A0"] + a.min_gain and time.time() + est * 60 <= deadline:
            log(line + " — подтверждаю сидом 1")
            res1, mins1, terr1 = trial(f"{tag}_s1", path, 1)
            if res1 is None:
                rec.update(status="упала", error=("seed 1: " + terr1)[:400])
                state["trials"].append(rec)
                save()
                continue
            A1, B1 = scores(res1)
            Am = (A0 + A1) / 2
            rec.update(A1=A1, Amean=Am, B=(B0 + B1) / 2, min=mins + mins1)
            verdict = "" if a.no_critic else critic(llm, best, rec, path, who, Am, (B0 + B1) / 2, log)
            rec["critic"] = verdict
            if verdict.startswith("REJECT"):
                rec["status"] = "отклонена критиком"
                rec["error"] = verdict[:300]
                log(f"    КРИТИК ОТКЛОНИЛ: {verdict[:200]}")
            elif Am > best["Amean"] + a.min_gain:
                rec["status"] = "оставлена"
                rec["dA"] = Am - best["Amean"]
                state["best"] = dict(rec)
                shutil.copy(path, os.path.join(W, "best.py"))
                log(f"    ОСТАВЛЕНА: A среднее двух сидов {Am:.4f} ({Am - best['Amean']:+.4f}) — новая лучшая")
            else:
                rec["status"] = "не подтвердилась"
                log(f"    не подтвердилась: среднее двух сидов {Am:.4f} ({Am - best['Amean']:+.4f})")
        else:
            rec.update(status="отброшена", B=B0)
            log(line + " — откат")
        state["trials"].append(rec)
        save()
    report(state, W, log, a)


CRITIC_SYS = """You are an independent reviewer of ML experiments for a high-frequency forecasting task (4 crypto
perpetuals, horizons 0.5/2/8 s, metric = daily Pearson correlation, realistic values 0.24-0.27). Another model changed a
neural-network file; the change improved the held-out score. Your job is to find reasons NOT to trust the result:
1) any way the network can see the future (non-causal convolution or padding on the right, shifts/rolls along time,
   statistics over the time axis or over the batch, state that contains future steps, mixing different days);
2) a gain that is implausibly large for such a change, or code that cannot do what the idea claims;
3) anything else suspicious (e.g. randomness that differs between chunks, evaluation-dependent behaviour).
Answer in English, first line exactly one of:
VERDICT: ACCEPT
VERDICT: REJECT - <one-line reason>
then at most 5 short lines of justification (cite the code lines)."""


def critic(llm, best, rec, path, who, Am, Bm, log):
    """Независимый критик: другая модель (не та, что предложила) читает разницу кода и цифры. → 'ACCEPT …' / 'REJECT …'."""
    import difflib
    old = open(best["file"], encoding="utf-8").read().splitlines()
    new = open(path, encoding="utf-8").read().splitlines()
    diff = "\n".join(difflib.unified_diff(old, new, "best.py", "candidate.py", lineterm="", n=2))[:14000]
    msg = (f"IDEA of the change: {rec['idea']}\n"
           f"Objective on held-out days (mean of 2 seeds; it is the GAIN of an existing 9-model ensemble when this network "
           f"is added, if values are ~0.000x): best {best['Amean']:.4f} -> candidate {Am:.4f} ({Am - best['Amean']:+.4f})\n\n"
           f"Diff:\n```diff\n{diff}\n```\n\nFull candidate file:\n```python\n{open(path, encoding='utf-8').read()[:16000]}```")
    n = len(llm.models)
    k = next((i for i, (p, m) in enumerate(llm.models) if f"{p}:{m}" == who), -1)
    fam = who.split(":", 1)[-1].split("/")[0]
    start = next((i for i, (p, m) in enumerate(llm.models) if m.split("/")[0] != fam), (k + 1) % max(1, n))
    txt, cw = llm.chat([{"role": "system", "content": CRITIC_SYS}, {"role": "user", "content": msg}], start=start,
                       max_tokens=3000)
    if txt is None:
        log("    критик недоступен — решение только по цифрам")
        return "ACCEPT (critic unavailable)"
    m = re.search(r"VERDICT:\s*(ACCEPT|REJECT)(.*)", txt)
    v = (m.group(1) + m.group(2)).strip() if m else "ACCEPT (unparsed)"
    log(f"    критик [{cw}]: {v[:200]}")
    with open(path + ".critic.txt", "w", encoding="utf-8") as f:
        f.write(f"critic: {cw}\n{txt}\n")
    return v + f"  [{cw}]"


def prompt(state, best, a):
    code = open(best["file"], encoding="utf-8").read()
    rows = []
    for t in state["trials"][-40:]:
        sc = "—" if t["A0"] is None else f"{t['A0']:.4f}" + ("" if t.get("A1") is None else f" / 2 seeds {t['Amean']:.4f}")
        d = "" if t.get("dA") is None else f"{t['dA']:+.4f}"
        st = {"база": "base", "оставлена": "KEPT (new best)", "отброшена": "discarded", "не подтвердилась":
              "discarded (2nd seed)", "упала": "crashed", "не прошла проверку": "rejected by check",
              "утечка": "LEAK (rejected)", "отклонена критиком": "rejected by reviewer"}.get(t["status"], t["status"])
        why = f" — {t['error'][:160]}" if t.get("error") else ""
        rows.append(f"| {t['n']} | {t['idea'][:150]} | {sc} | {d} | {st}{why} | {t['min']:.0f} | {t.get('params') or ''} |")
    hist = "\n".join(rows) if rows else "(no experiments yet)"
    obj = ("SCORE A = how much the existing ensemble (LightGBM + 3 GRU networks like the base + others) improves on "
           "held-out days when your network's forecast is added to it with the best weight" if a.objective == "ens"
           else "score A = Pearson score of the network alone on held-out days")
    return f"""Objective: {obj}.

## Current best file (trial #{best['n']}, score A seed 0 = {best['A0']:+.4f}, mean of 2 seeds = {best['Amean']:+.4f})
```python
{code}```

## History (score A on held-out days; Δ is vs the best at that time; a change is kept only if it beats the best by > {a.min_gain})
| # | idea | score A | Δ | result | min | params |
|---|---|---|---|---|---|---|
{hist}

## Your task
Propose ONE new experiment that is likely to raise score A, as a modification of the current best file.
Do not repeat ideas that were already tried (see the history). Answer in the required format: the IDEA line,
then the complete file in one ```python block."""


def report(state, W, log, a):
    tr = state["trials"]
    if not tr:
        log("попыток ещё нет")
        return
    base, best = state["base"], state["best"]
    cnt = {}
    for t in tr[1:]:
        cnt[t["status"]] = cnt.get(t["status"], 0) + 1
    lines = ["", "=== ИТОГ autoresearch", f"попыток модели: {len(tr) - 1}  ({', '.join(f'{k} {v}' for k, v in cnt.items())})"]
    lines.append(f"{'#':>4}  {'A сид0':>7}  {'A 2 сида':>8}  {'Δ':>8}  {'B':>7}  {'мин':>4}  статус / идея")
    for t in tr:
        f = lambda v: "   —   " if v is None else f"{v:.4f}"
        lines.append(f"{t['n']:>4}  {f(t['A0']):>7}  {f(t['Amean']):>8}  "
                     f"{'' if t.get('dA') is None else format(t['dA'], '+.4f'):>8}  {f(t.get('B')):>7}  {t['min']:>4.0f}  "
                     f"{t['status']}: {t['idea'][:90]}" + (f"  [{t['error'][:80]}]" if t.get("error") else ""))
    if best["n"] == 0:
        lines.append("\nЛучше исходной сети не нашлось.")
    else:
        dA, dB = best["Amean"] - base["Amean"], best["B"] - base["B"]
        lines += ["", f"ЛУЧШАЯ: попытка {best['n']} ({best['file']}) — {best['idea']}",
                  f"  дни A (их видела модель): {base['Amean']:.4f} → {best['Amean']:.4f} ({dA:+.4f})",
                  f"  дни B (модель их НЕ видела — ограждение): {base['B']:.4f} → {best['B']:.4f} ({dB:+.4f})",
                  "  ВЫВОД: " + ("прирост подтвердился на скрытых днях — сеть стоит обучить полностью (150 дней, 2 сида)"
                                 if dB > 0 else "на скрытых днях прироста нет — находке не верим (подгонка под дни A)"),
                  f"  файл лучшей сети: {os.path.join(W, 'best.py')}"]
    txt = "\n".join(lines)
    log(txt)
    with open(os.path.join(W, "report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    try:
        from textio import utf8_console
        utf8_console()
    except ImportError:
        pass
    main()
