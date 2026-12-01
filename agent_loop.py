"""AI-агент, который сам строит признаки (третий подход Андрея). Бесплатные LLM: Groq (основной), Gemini (запасной).

Цикл: LLM получает правила, API данных, список наших признаков, известные факты и ВСЮ историю своих попыток с
вердиктами стенда → присылает 3 новых признака (код) → каждый проверяется feature_lab.py в отдельном процессе с
ограничением по времени (песочница, причинность обрезкой дня, дубли наших признаков, польза сверх ансамбля на
днях внутренней проверки) → результат возвращается агенту в следующем запросе.

Ключи — только из переменных окружения GROQ_API_KEY / GEMINI_API_KEY (в логи не пишутся).
Модели агент берёт из списка моделей провайдера (/models); можно задать вручную:
  AGENT_GROQ_MODELS="openai/gpt-oss-120b,..."   AGENT_GEMINI_MODELS="gemini-...-flash,...".

  py -3.13 agent_loop.py --hours 2              пробный прогон
  py -3.13 agent_loop.py --hours 12 --resume    ночной прогон (продолжает историю)
  py -3.13 agent_loop.py --stage D:\\hft\\agent\\stage2 --out D:\\hft\\agent2 --hints defense --mutate D:\\hft\\agent\\confirmed --hours 8
                                               второй заход: стенд на признаках base…v7, находки с защит, варианты подтверждённых
Итог: D:\\hft\\agent\\log.jsonl (все попытки), leaderboard.csv, summary.txt, accepted\\*.py (принятые признаки).
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from feature_lab import API_DOC, STAGE  # noqa: E402

PROVIDERS = {
    "groq": {"url": os.environ.get("AGENT_GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"), "env": "GROQ_API_KEY",
             "models": [m for m in os.environ.get("AGENT_GROQ_MODELS", "").split(",") if m],
             # предпочтения: сильные для кода модели первыми; что из этого реально есть — спрашиваем у API (/models)
             "prefer": ["openai/gpt-oss-120b", "moonshotai/kimi-k2", "qwen/qwen3", "meta-llama/llama-4-maverick",
                        "llama-3.3-70b", "openai/gpt-oss-20b", "meta-llama/llama-4-scout"]},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "env": "GEMINI_API_KEY",
               "models": [m for m in os.environ.get("AGENT_GEMINI_MODELS", "").split(",") if m], "prefer": []},
}
BAD_WORDS = ("image", "tts", "audio", "live", "embed", "vision", "guard", "whisper", "veo", "imagen", "native", "preview-tts",
             "compound", "playai", "safeguard", "prompt-guard")


def discover(p, logf):
    """Список моделей провайдера из /models → подходящие для текста, в порядке предпочтения."""
    P = PROVIDERS[p]
    if P["models"]:
        return P["models"]
    url = P["url"].rsplit("/chat/completions", 1)[0] + "/models"
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ[P["env"]],
                                                   "User-Agent": "hft-feature-agent/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ids = [m.get("id", "") for m in json.loads(r.read().decode("utf-8")).get("data", [])]
    except Exception as e:                                   # noqa: BLE001
        say(f"  {p}: список моделей не получен ({type(e).__name__}: {str(e)[:120]})", logf)
        return []
    ids = [i.split("models/", 1)[-1] for i in ids if i and not any(b in i.lower() for b in BAD_WORDS)]
    if p == "gemini":
        fl = [i for i in ids if "flash" in i.lower() or "pro" in i.lower()]

        def ver(i):
            m = re.search(r"(\d+(?:\.\d+)?)", i)
            return float(m.group(1)) if m else 0.0
        # сначала новые flash (не lite), потом lite, потом pro (у pro бесплатный лимит маленький)
        fl.sort(key=lambda i: (("pro" in i.lower()) * 2 + ("lite" in i.lower()), -ver(i), "exp" in i.lower(), len(i)))
        out = fl[:4]
    else:
        out = []
        for pref in P["prefer"]:
            out += [i for i in ids if i.startswith(pref) and i not in out]
        out = out[:5]
    say(f"  {p}: модели {', '.join(out) if out else '— нет подходящих'}", logf)
    return out

SYSTEM = """You are a market-microstructure researcher in an HFT team. Your job: invent NEW causal features that
predict the log-return of the mid price of Binance perpetual futures (BTC, ETH, SOL, 1000PEPE) over 0.5 s, 2 s and 8 s.
Metric: Pearson correlation per day, averaged. We already have a strong ensemble (LightGBM, ridge, CatBoost, MLP,
GRU, order-book CNN) with score ~0.25 on ~190 features. A feature is useful only if it carries information BEYOND
that ensemble: the test bench measures the partial correlation of your feature with the target given the ensemble
forecast, and rejects near-duplicates of our features (|corr| > 0.9 or R^2 > 0.8 on all our features).

DATA API (Python, numpy as np):
{api}

HARD RULES (the bench enforces them; violations are rejected automatically):
- Only `def feature(ctx):` (helper defs allowed). No import, no try/with/class, no names starting with "_".
- Only numpy functions via np.<name> and the ctx API. No Python loops over all 864000 bars (timeout).
- STRICT CAUSALITY: the value at bar t may use only bars <= t. No whole-day statistics (np.mean/np.std/np.percentile
  of the full series, sorting, global normalisation, np.roll forward, convolutions that look ahead). The bench
  recomputes your feature on the day truncated at a random bar T and requires identical values before T.
- Return a float array of length ctx.n. NaN is allowed. If a market is missing (ctx.has('usd1') is False), return zeros.
- Prefer ideas grounded in how THIS market works (queues, quote updates, cross-market lead-lag, trade arrival,
  spread/tick effects, stale quotes, funding/basis, regime of volatility), not textbook lists.

OUTPUT FORMAT — exactly {k} candidates, each:
### NAME: short_snake_case_name
### IDEA: one line — the hypothesis and why it should add information beyond book imbalance and order flow
```python
def feature(ctx):
    ...
```"""

FACTS = """Known facts about this data (measured):
- Best-quote imbalance (imb1) dominates at 500 ms; book depth beyond 2 bp adds almost nothing; depth within 1-2 bp helps.
- BTC/USD1 and ETH/USD1 spot quotes lead the perps by 100-300 ms (corr 0.20 at +100 ms vs 0.06 reverse); USDC spot
  and USDT spot LAG the perp. SOL is led by the ETH perp; 1000PEPE by its USDC perp.
- Price gaps between markets of the same coin close in 3-6 s.
- Trade-flow imbalance adds little after book imbalance; queue depletion helps a bit.
- In volatile periods the 500 ms horizon becomes MORE predictable and 8 s LESS (day-level corr of 8 s score with
  volatility is -0.86).
- When the price moves, the sign is right 72-86% of the time; much of the error is WHEN the price moves.
- ~30% of 100 ms bars of USD1 change mid; the perp mid changes rarely (1-tick spread, deep queues).
- The bench corrects for multiple testing: the more attempts, the stricter the p-value per cell. Weak noisy ideas
  will not pass; aim for a few strong, well-motivated features rather than many variations of one idea."""


AFML_HINTS = """Ideas from Lopez de Prado, "Advances in Financial Machine Learning", ch. 19 (microstructural features) that we do
NOT have yet — adapt them causally to 100 ms bars of the perp (trades exist only for the 4 perps):
- Kyle's lambda: rolling regression slope of mid change on signed traded volume (buy_qty - sell_qty).
- Amihud illiquidity: rolling sum |log-return| / rolling traded notional.
- Roll measure: 2*sqrt(max(0, -cov(dp_t, dp_{t-1}))) over a rolling window — effective spread from bounce.
- VPIN: buy/sell imbalance over volume buckets (equal-volume clock), rolling over the last n buckets.
- Tick rule / sequential trade-direction runs; Corwin-Schultz or Parkinson high-low volatility on short windows.
- Second-generation: interaction of these with the regime (volatility) or with the cross-market lead."""


DEFENSE_HINTS = """Findings of other teams on the same data (defense 14.11) — hypotheses to build on. Some of them are already in
our features (v7 block: per-market 100-500 ms returns of every perp and spot, per-peer imbalance and trade flow,
stale-quote age, ask/bid distance to the last trade, depth imbalance to 0.5..30 bp, |return| clustering, time of day);
look for what is NOT captured by plain versions of these:
- The perp book sometimes FREEZES for seconds to minutes while trades and spot keep moving; during a freeze 500 ms
  targets are ~0, at the restart the perp jumps by the spot drift accumulated during the freeze.
- Perp premium over spot predicts the SIZE of the next move (U-shape: large |premium deviation| -> large moves), not
  the sign; on weekends the premium is more persistent and its distribution multi-modal.
- |jump size| is autocorrelated (0.23 at lag 1, ~0.15 for many lags) while the signed jump decorrelates fast;
  after a k-tick jump the next jump is most likely again k ticks.
- Market makers widening the spread on ONE side (bid farther from the last trade than ask, or vice versa) is a
  signal (~12% of observations, ~0.10 out-of-sample corr for BTC).
- Stablecoin-converted prices (USDC/FDUSD/USD1 quotes x stablecoin rate) give a fair value; FDUSD markets changed in
  Feb 2026 (one-tick spreads, little trading) — do not rely on FDUSD before February.
- Execution cost to walk the book for a calibrated size on bid vs ask side (sum and difference)."""

FOCUS = """Where help is needed most: our ensemble lags the best competitor mostly at the 500 ms horizon for SOL and
1000PEPE (and least at 8 s). A feature that is significant in those cells is worth more than one that only helps BTC 8 s."""


def say(msg, logf=None):
    print(msg, flush=True)
    if logf:
        with open(logf, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


class LLM:
    def __init__(self, order, logf):
        self.order = [p for p in order if os.environ.get(PROVIDERS[p]["env"])]
        for p in self.order:
            PROVIDERS[p]["models"] = discover(p, logf)
        self.order = [p for p in self.order if PROVIDERS[p]["models"]]
        self.cool = {}
        self.deadline = float("inf")
        self.maxtok = {}
        self.dead = set()
        self.calls = 0
        self.logf = logf
        if not self.order:
            raise SystemExit("нет ключей или доступных моделей: задайте GROQ_API_KEY и/или GEMINI_API_KEY")

    def chat(self, messages, max_tokens=4000):
        """Перебирает модели; если все на паузе лимитов — ждёт ближайшую (а не сдаётся), пока не выйдет время прогона."""
        while True:
            for p in self.order:
                for m in PROVIDERS[p]["models"]:
                    key = (p, m)
                    if key in self.dead or self.cool.get(key, 0) > time.time():
                        continue
                    q = {"model": m, "messages": messages, "temperature": 0.9,
                         "max_tokens": self.maxtok.get(key, max_tokens)}
                    if "gpt-oss" in m:          # рассуждающие модели: иначе съедают все токены на рассуждения
                        q["reasoning_effort"] = "low" if "20b" in m else "medium"
                    elif p == "gemini":
                        q["reasoning_effort"] = "low"
                    body = json.dumps(q).encode()
                    req = urllib.request.Request(PROVIDERS[p]["url"], data=body, method="POST", headers={
                        "Content-Type": "application/json", "User-Agent": "hft-feature-agent/1.0",
                        "Authorization": "Bearer " + os.environ[PROVIDERS[p]["env"]]})
                    try:
                        with urllib.request.urlopen(req, timeout=240) as r:
                            js = json.loads(r.read().decode("utf-8"))
                        self.calls += 1
                        txt = js["choices"][0]["message"].get("content") or ""
                        if txt.strip():
                            return txt, f"{p}:{m}"
                        say(f"  {p}:{m} вернул пустой ответ", self.logf)
                    except urllib.error.HTTPError as e:
                        msg = e.read().decode("utf-8", "replace")[:300]
                        if e.code in (401, 403):
                            self.dead.add(key)
                            say(f"  {p}:{m}: доступ запрещён ({e.code}) — ключ неверный или модель недоступна; "
                                f"больше не пробую. {msg}", self.logf)
                        elif "too large" in msg.lower() or "context_length" in msg.lower():
                            if self.maxtok.get(key, max_tokens) > 2000:
                                self.maxtok[key] = 2000
                                say(f"  {p}:{m}: запрос велик для бесплатного лимита — дальше прошу ответ короче (2000 токенов)", self.logf)
                            else:
                                self.cool[key] = time.time() + 3600
                                say(f"  {p}:{m}: запрос велик для бесплатного лимита — на час пропускаю", self.logf)
                        elif e.code == 404 or (e.code == 400 and "model" in msg.lower()):
                            self.dead.add(key)
                            say(f"  {p}:{m}: модели нет ({e.code}) — пропускаю. {msg}", self.logf)
                        else:
                            wait = 90 if e.code == 429 else 30
                            mw = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
                            if mw:
                                wait = int(mw.group(1) or 0) * 3600 + int(mw.group(2) or 0) * 60 + float(mw.group(3)) + 2
                            elif "quota" in msg.lower():     # суточная квота (Gemini) — раньше чем через 3 ч не вернётся
                                wait = 3 * 3600
                            self.cool[key] = time.time() + wait
                            say(f"  {p}:{m}: HTTP {e.code} — пауза {wait} с для этой модели. {msg[:150]}", self.logf)
                    except Exception as e:                       # noqa: BLE001 — сеть, таймаут, разбор
                        self.cool[key] = time.time() + 30
                        say(f"  {p}:{m}: {type(e).__name__}: {str(e)[:150]}", self.logf)
            alive = [(p, m) for p in self.order for m in PROVIDERS[p]["models"] if (p, m) not in self.dead]
            if not alive:
                return None, "все модели недоступны"
            wait = max(5.0, min(self.cool.get(k, 0) for k in alive) - time.time())
            if time.time() + wait > self.deadline:
                return None, "время прогона вышло, пока модели на паузе лимитов"
            if wait > 60:
                say(f"  все модели на паузе лимитов — жду {wait / 60:.0f} мин (до {time.strftime('%H:%M', time.localtime(time.time() + wait))})",
                    self.logf)
            time.sleep(wait + 1)


def parse(text):
    """Блоки NAME/IDEA/```python```; терпим к разметке (**NAME:**, 1. NAME:, без NAME — имя из комментария)."""
    out = []
    text = text.replace("\r\n", "\n")
    for blk in re.split(r"(?=^[#*>\s\d.)-]*\**\s*NAME\s*\**\s*:)", text, flags=re.M):
        mc = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", blk, flags=re.S)
        if not mc or "def feature" not in mc.group(1):
            continue
        mn = re.search(r"NAME\s*\**\s*:\s*\**\s*`?([A-Za-z0-9_\-]+)", blk)
        if not mn:
            mn = re.search(r"#\s*([a-z][a-z0-9_]{3,40})", mc.group(1))
        if not mn:
            mn = re.match(r"(.*)", f"feat_{len(out) + 1}_{int(time.time()) % 100000}")
        mi = re.search(r"IDEA\s*\**\s*:\s*(.+)", blk)
        name = re.sub(r"[^a-z0-9_]", "_", mn.group(1).lower())[:48].strip("_") or "feat"
        out.append({"name": name, "idea": (mi.group(1).strip(" *") if mi else "")[:300], "code": mc.group(1).strip() + "\n"})
    return out


def history_lines(hist, n=24):
    rows = []
    for h in hist[-n:]:
        r = h["result"]
        sc = r.get("score")
        sc = f"{sc:.4f}" if isinstance(sc, (int, float)) else "-"
        be = r.get("best_effect")
        be = f"{r.get('best_cell', '')} {be:+.4f}" if isinstance(be, (int, float)) else ""
        rows.append(f"- {h['name']}: {r.get('verdict')} | {sc} | {be} | {r.get('reason', '')[:110]} | {h['idea'][:80]}")
    return "\n".join(rows) if rows else "(no attempts yet)"


def compact_names(names):
    """Список признаков покороче (токены дороги на бесплатных лимитах): группы по общему префиксу."""
    groups = {}
    for n in names:
        k = re.split(r"_(?=\d)|_(?=[a-z]+\d)", n)[0]
        groups.setdefault(k, []).append(n[len(k):].lstrip("_") or "·")
    return "; ".join(f"{k}[{','.join(v)}]" if len(v) > 1 else k + ("_" + v[0] if v[0] != "·" else "")
                     for k, v in groups.items())


def write_outputs(out, hist):
    with open(os.path.join(out, "leaderboard.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["name", "verdict", "score", "best_cell", "best_effect", "n_sig", "dup_corr", "dup_with", "dup_r2",
                    "reason", "idea", "model", "time"])
        for h in sorted(hist, key=lambda h: -(h["result"].get("score") or 0)
                        if h["result"].get("verdict") in ("принят", "слабый") else 1):
            r = h["result"]
            w.writerow([h["name"], r.get("verdict"), r.get("score"), r.get("best_cell"), r.get("best_effect"),
                        r.get("n_sig"), r.get("dup_corr"), r.get("dup_with"), r.get("dup_r2"), r.get("reason"),
                        h["idea"], h.get("model"), h.get("time")])
    cnt = {}
    for h in hist:
        cnt[h["result"].get("verdict")] = cnt.get(h["result"].get("verdict"), 0) + 1
    good = [h for h in hist if h["result"].get("verdict") in ("принят", "слабый")]
    good.sort(key=lambda h: -(h["result"].get("score") or 0))
    lines = [f"Попыток: {len(hist)}; " + ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items(), key=str)),
             "", "Лучшие причинные и не дубли (score = средняя |частная корр.| по 12 клеткам):"]
    for h in good[:20]:
        r = h["result"]
        lines.append(f"  {h['name']:36} {r['verdict']:8} score {r['score']:.4f}  значимых клеток {r.get('n_sig')}  "
                     f"лучшая {r.get('best_cell')} {r.get('best_effect'):+.4f}  max|corr| с нашими {abs(r.get('dup_corr', 0)):.2f}")
        lines.append(f"      {h['idea'][:200]}")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=STAGE)
    ap.add_argument("--out", default=r"D:\hft\agent")
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--max-calls", type=int, default=400, help="не больше запросов к LLM за прогон")
    ap.add_argument("--timeout", type=int, default=600, help="секунд на оценку одного признака")
    ap.add_argument("--provider", default="groq,gemini", help="порядок: groq,gemini")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hints", default="", help="через запятую: afml — идеи из гл. 19 де Прадо; defense — находки с защит 14.11")
    ap.add_argument("--mutate", default="", help="папка с принятыми признаками (*.py): агент предлагает их варианты")
    ap.add_argument("--no-focus", action="store_true", help="не говорить агенту, какие клетки важнее")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "work"), exist_ok=True)
    acc_dir = os.path.join(a.out, "accepted")
    logf = os.path.join(a.out, "agent_run.txt")
    logj = os.path.join(a.out, "log.jsonl")
    if not os.path.isfile(os.path.join(a.stage, "stage.json")):
        raise SystemExit(f"нет стенда {a.stage} — сначала: py -3.13 feature_lab.py prep --weights ...")
    with open(os.path.join(a.stage, "stage.json"), encoding="utf-8") as f:
        st = json.load(f)
    hist = []
    if a.resume and os.path.isfile(logj):
        with open(logj, encoding="utf-8") as f:
            hist = [json.loads(x) for x in f if x.strip()]
    elif os.path.isfile(logj):
        os.replace(logj, logj + f".{int(time.time())}.bak")
    seeds = []
    if a.mutate:
        for fn in sorted(os.listdir(a.mutate)):
            if fn.endswith(".py"):
                with open(os.path.join(a.mutate, fn), encoding="utf-8") as f:
                    seeds.append((fn[:-3], f.read()))
        if not seeds:
            raise SystemExit(f"--mutate: в {a.mutate} нет *.py")
    llm = LLM([p.strip() for p in a.provider.split(",") if p.strip() in PROVIDERS], logf)
    say(f"=== агент {time.strftime('%Y-%m-%d %H:%M')}; провайдеры: {', '.join(llm.order)}; дней в стенде "
        f"{len(st['days'])}; история {len(hist)} попыток; до {a.hours} ч", logf)
    names = compact_names(st["names"])
    system = SYSTEM.replace("{api}", API_DOC).replace("{k}", str(a.batch))
    t_end = time.time() + a.hours * 3600
    llm.deadline = t_end
    while time.time() < t_end and llm.calls < a.max_calls:
        acc = [h for h in hist if h["result"].get("verdict") == "принят"]
        hs = {x.strip() for x in a.hints.split(",") if x.strip()}
        facts = (FACTS + ("\n\n" + AFML_HINTS if "afml" in hs else "") + ("\n\n" + DEFENSE_HINTS if "defense" in hs else "")
                 + ("" if a.no_focus else "\n\n" + FOCUS))
        mut = ""
        if seeds:
            pick = [seeds[(len(hist) // a.batch + i) % len(seeds)] for i in range(min(3, len(seeds)))]
            mut = ("\n\nSEED FEATURES that already passed the bench (code below). At least one of your candidates must be a "
                   "VARIATION of one of them: another leader market, window/halflife, normalisation, a regime interaction "
                   "(volatility, freeze, spread state), or a combination of two seeds. Keep it causal and not a near-duplicate.\n"
                   + "\n".join(f"--- {nm} ---\n{code.strip()}" for nm, code in pick))
        user = (f"{facts}\n\nOUR EXISTING FEATURES (names): {names}\n\n"
                f"ACCEPTED SO FAR ({len(acc)}): " + ("; ".join(f"{h['name']} — {h['idea'][:80]}" for h in acc[-15:]) or "none")
                + mut + f"\n\nYOUR PREVIOUS ATTEMPTS AND THE BENCH VERDICTS (latest last):\n{history_lines(hist)}\n\n"
                f"Propose {a.batch} NEW features, different from everything above. Learn from the rejection reasons: "
                f"fix causality errors, avoid duplicates of our features, push ideas that scored best further.")
        text, model = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        if text is None:                 # chat сам ждёт лимиты; None — все модели отключены или время вышло
            say(f"  стоп: {model}", logf)
            break
        cands = parse(text)[: a.batch]
        if not cands:
            say(f"  {model}: не разобрал ответ (нет блоков NAME + ```python```)", logf)
            hist.append({"name": "format_error", "idea": "", "code": "", "model": model, "time": time.strftime("%H:%M"),
                         "result": {"verdict": "отклонён", "reason": "answer not in the required format"}})
            continue
        for c in cands:
            used = {h["name"] for h in hist}
            nm, k = c["name"], 2
            while nm in used:
                nm, k = f"{c['name']}_{k}", k + 1
            cp = os.path.join(a.out, "work", f"{nm}.py")
            jp = os.path.join(a.out, "work", f"{nm}.json")
            with open(cp, "w", encoding="utf-8") as f:
                f.write(c["code"])
            t0 = time.time()
            try:
                subprocess.run([sys.executable, os.path.join(HERE, "feature_lab.py"), "eval", "--code", cp, "--json", jp,
                                "--stage", a.stage, "--accepted", acc_dir, "--trials", str(len(hist) + 1)],
                               timeout=a.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
                with open(jp, encoding="utf-8") as f:
                    res = json.load(f)
            except subprocess.TimeoutExpired:
                res = {"status": "error", "verdict": "отклонён", "reason": f"timeout > {a.timeout} s (too slow: Python loop?)"}
            except (OSError, ValueError) as e:
                res = {"status": "error", "verdict": "отклонён", "reason": f"bench crashed: {e}"[:300]}
            if res.get("verdict") == "принят":
                subprocess.run([sys.executable, os.path.join(HERE, "feature_lab.py"), "accept", "--code", cp, "--name", nm,
                                "--stage", a.stage, "--accepted", acc_dir], timeout=a.timeout, check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            h = {"name": nm, "idea": c["idea"], "code": c["code"], "model": model, "time": time.strftime("%Y-%m-%d %H:%M"),
                 "result": res}
            hist.append(h)
            with open(logj, "a", encoding="utf-8") as f:
                f.write(json.dumps(h, ensure_ascii=False, default=float) + "\n")
            sc = res.get("score")
            say(f"  [{len(hist):4d}] {nm:36} {res.get('verdict', '?'):8} "
                f"{('score %.4f' % sc) if isinstance(sc, (int, float)) else '':12} {res.get('reason', '')[:110]}  "
                f"({time.time() - t0:.0f} с, {model})", logf)
        write_outputs(a.out, hist)
    write_outputs(a.out, hist)
    say(f"=== ГОТОВО {time.strftime('%Y-%m-%d %H:%M')}: попыток {len(hist)}, запросов к LLM {llm.calls}. "
        f"Пришлите {os.path.join(a.out, 'summary.txt')} и agent_run.txt", logf)


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        try:
            s_.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError, OSError):
            pass
    main()
