"""autoresearch для СЛОЖЕНИЯ ансамбля (28.11): языковая модель правит только файл сложения (fit + predict),
участники ансамбля, таргет, метрика и дни не меняются. Обучения сетей нет — одна попытка ~1–5 мин.

Цикл:
  1. Модель получает program_blend.md, текущий лучший файл и таблицу прошлых попыток → IDEA + новый файл.
  2. Проверка кода без запуска (только numpy / math / lightgbm, без файлов, сети, eval).
  3. blend_eval.py score: проверка (причинность predict, чистота, скорость), затем 3 прогона в отдельных процессах:
     2 половины дней отбора (честная оценка SCORE) и ограждение (каждый 3-й день, модель его не видит).
  4. Оставляем, если SCORE > лучшего + --min-gain, приросты по дням устойчивы (перестановочный тест знаков,
     p ≤ --max-p) и ограждение не хуже лучшего больше чем на --guard-tol. Иначе — откат.
  5. В конце: валидация (62 дня, полная сетка) исходного и лучшего файлов — только в отчёт, модель её не видит.
Состояние — <work>\\state.json (после отключения света запуск продолжает с того же места).

  py -3.13 autoresearch_blend.py --hours 6            (обычно через run_blend.ps1)
  py -3.13 autoresearch_blend.py --report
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from autoresearch_gru import LLM          # noqa: E402  (те же языковые модели и ключи, что у агента сетей)

ALLOWED_IMPORTS = {"numpy", "math", "lightgbm"}
BAN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint",
             "setattr", "delattr", "exit", "quit", "help", "memoryview", "getattr"}
BAN_ATTRS = {"load", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
             "memmap", "save_model", "load_model", "system", "popen", "spawn", "fork", "remove", "unlink", "rmtree",
             "seed"}
STATUS_EN = {"база": "base", "оставлена": "KEPT (new best)", "отброшена": "discarded", "неустойчиво":
             "discarded (gain not consistent over days)", "ограждение хуже": "discarded (worse on unseen days)",
             "упала": "crashed", "не прошла проверку": "rejected by check", "утечка": "LEAK (rejected)"}


def static_check(code):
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
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global/nonlocal is not allowed (predict must keep no state between calls)"
        elif isinstance(node, ast.Name) and node.id in BAN_NAMES:
            return f"{node.id} is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr != "__init__":
                return f"attribute {node.attr} is not allowed"
            if node.attr in BAN_ATTRS:
                return f".{node.attr} is not allowed (use numpy.random.default_rng(<fixed seed>) for randomness)" \
                    if node.attr == "seed" else f".{node.attr} is not allowed"
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for f in ("fit", "predict"):
        if f not in names:
            return f"no top-level function {f}"
    return ""


def parse_reply(txt):
    mi = re.search(r"IDEA\s*\**\s*:\s*\**\s*(.+)", txt)
    idea = (mi.group(1).strip(" *") if mi else "")[:300]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", txt, flags=re.S)
    blocks = [b for b in blocks if "def fit" in b and "def predict" in b]
    return idea, (max(blocks, key=len).strip() + "\n" if blocks else None)


def sign_flip_p(d, n=20000, seed=0):
    """Односторонний перестановочный тест: доля случайных перемен знаков дневных приростов со средним ≥ наблюдаемого."""
    d = np.asarray(d, float)
    if len(d) == 0 or not np.isfinite(d).all():
        return 1.0
    obs = d.mean()
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(d)))
    return float(((s * np.abs(d)).mean(1) >= obs - 1e-15).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--min-gain", type=float, default=0.0002)
    ap.add_argument("--max-p", type=float, default=0.10)
    ap.add_argument("--guard-tol", type=float, default=0.0002)
    ap.add_argument("--repairs", type=int, default=2)
    ap.add_argument("--providers", default="openrouter,gemini,groq")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--work", default=r"D:\hft\autoresearch_blend")
    ap.add_argument("--cache", default=r"D:\hft\blend_cache")
    ap.add_argument("--preds-val", default=r"D:\hft\preds\valid")
    ap.add_argument("--timeout", type=int, default=900, help="предел одного шага оценки, с")
    ap.add_argument("--max-score", type=float, default=0.35, help="выше — утечка")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--no-valid", action="store_true", help="в конце не считать валидацию")
    a = ap.parse_args()

    W = a.work
    for sub in ("blends", "logs"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    logp = os.path.join(W, "log.txt")

    def log(s):
        print(s, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    stp = os.path.join(W, "state.json")
    state = json.load(open(stp, encoding="utf-8")) if os.path.isfile(stp) else {"n": 0, "trials": [], "best": None}

    def save():
        tmp = stp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=1)
        os.replace(tmp, stp)

    if a.report:
        report(state, W, log, a)
        return

    meta = json.load(open(os.path.join(a.cache, "meta.json"), encoding="utf-8"))
    deadline = time.time() + a.hours * 3600
    program = open(os.path.join(HERE, "program_blend.md"), encoding="utf-8").read()

    def score(path):
        cmd = [sys.executable, os.path.join(HERE, "blend_eval.py"), "score", "--blend", path, "--cache", a.cache,
               "--timeout", str(a.timeout)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=a.timeout * 4 + 60)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "evaluation took too long"}
        js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if not js:
            return {"ok": False, "error": ("evaluation crashed: " + (r.stderr or r.stdout)[-700:]).strip()}
        return json.loads(js[-1])

    # ---------------- исходный файл
    if state["best"] is None:
        bp = os.path.join(W, "blends", "000_base.py")
        shutil.copy(os.path.join(HERE, "blends", "base_blend.py"), bp)
        log(f"--- исходное сложение (веса по 12 клеткам, как сейчас)  {time.strftime('%H:%M')}")
        res = score(bp)
        if not res.get("ok"):
            raise SystemExit(f"исходное сложение не прошло оценку: {res.get('error')}")
        rec = {"n": 0, "file": bp, "idea": "base: per-cell non-negative weights maximising the metric", "model": "",
               "status": "база", "cv": res["cv"], "guard": res["guard"], "cv_days": res["cv_days"], "p": None,
               "d": 0.0, "sec": res["sec"], "error": ""}
        state["best"] = dict(rec)
        state["trials"].append(rec)
        save()
        shutil.copy(bp, os.path.join(W, "best.py"))
        log(f"  SCORE {res['cv']:.4f}, ограждение {res['guard']:.4f}, {res['sec']:.0f} с")

    llm = LLM([p.strip() for p in a.providers.split(",") if p.strip()], log)
    llm.deadline = deadline
    mem = ", ".join(f"{k}: {m}" for k, m in enumerate(meta["members"]))
    est = 5 * 60
    r = 0
    while r < a.rounds:
        if time.time() + est > deadline:
            log("  до срока меньше одной попытки — заканчиваю")
            break
        best = state["best"]
        n = state["n"] + 1
        path = os.path.join(W, "blends", f"{n:03d}.py")
        msgs = [{"role": "system", "content": program}, {"role": "user", "content": prompt(state, best, a, mem)}]
        idea, err, who, res = "", "", "", {}
        log(f"--- попытка {n}  {time.strftime('%H:%M')}")
        for _ in range(a.repairs + 1):
            txt, who = llm.chat(msgs, start=(r if a.rotate else 0))
            if txt is None:
                log(f"  языковые модели недоступны ({who}) — заканчиваю")
                r = a.rounds
                break
            idea2, code = parse_reply(txt)
            idea = idea2 or idea
            if code is None:
                err = "no ```python block with def fit and def predict in the answer"
            else:
                err = static_check(code)
                if not err:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(code)
                    res = score(path)
                    err = "" if res.get("ok") else res.get("error", "evaluation failed")
            if not err:
                break
            log(f"    [{who}] отклонено: {err[:200]}")
            msgs += [{"role": "assistant", "content": txt[:15000]},
                     {"role": "user", "content": f"The file was rejected:\n{err}\n"
                                                 f"Fix the problem (keep the idea if possible) and return IDEA and the FULL file again."}]
        if txt is None:
            break
        state["n"] = n
        r += 1
        rec = {"n": n, "file": path, "idea": idea, "model": who, "cv": None, "guard": None, "p": None, "d": None,
               "sec": res.get("sec", 0.0), "error": ""}
        if err:
            rec.update(status="не прошла проверку", error=err[:300])
            state["trials"].append(rec)
            save()
            continue
        cv, gd = res["cv"], res["guard"]
        dd = np.array(res["cv_days"]) - np.array(best["cv_days"])
        p = sign_flip_p(dd)
        rec.update(cv=cv, guard=gd, cv_days=res["cv_days"], p=p, d=cv - best["cv"])
        log(f"    [{who}] {idea[:160]}")
        line = (f"    SCORE {cv:.4f} ({cv - best['cv']:+.4f} к лучшему, p {p:.2f}), ограждение {gd:.4f} "
                f"({gd - best['guard']:+.4f}), {res['sec']:.0f} с")
        if cv > a.max_score or gd > a.max_score:
            rec.update(status="утечка", error=f"LEAK: score {max(cv, gd):.3f} is impossible on this data (~0.26)")
            log(line + " — УТЕЧКА, отклонено")
        elif cv <= best["cv"] + a.min_gain:
            rec["status"] = "отброшена"
            log(line + " — откат")
        elif p > a.max_p:
            rec["status"] = "неустойчиво"
            log(line + " — прирост неустойчив по дням, откат")
        elif gd < best["guard"] - a.guard_tol:
            rec["status"] = "ограждение хуже"
            log(line + " — на днях ограждения хуже, откат")
        else:
            rec["status"] = "оставлена"
            state["best"] = dict(rec)
            shutil.copy(path, os.path.join(W, "best.py"))
            log(line + " — ОСТАВЛЕНА, новый лучший")
        est = max(60, 0.7 * est + 0.3 * (res["sec"] + 60))
        state["trials"].append(rec)
        save()

    report(state, W, log, a)
    if not a.no_valid and state["best"]["n"] != 0:
        log(f"--- валидация (62 дня, полная сетка; модель её не видела)  {time.strftime('%H:%M')}")
        cmd = [sys.executable, os.path.join(HERE, "blend_eval.py"), "valid", "--blend", state["trials"][0]["file"],
               state["best"]["file"], "--cache", a.cache, "--preds-val", a.preds_val,
               "--out", os.path.join(W, "valid.json")]
        rr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        for ln in (rr.stdout + rr.stderr).strip().splitlines():
            log("  " + ln)


def prompt(state, best, a, mem):
    code = open(best["file"], encoding="utf-8").read()
    rows = []
    for t in state["trials"][-60:]:
        sc = "—" if t["cv"] is None else f"{t['cv']:.4f}"
        d = "" if t.get("d") is None else f"{t['d']:+.4f}"
        pp = "" if t.get("p") is None else f"{t['p']:.2f}"
        why = f" — {t['error'][:160]}" if t.get("error") else ""
        rows.append(f"| {t['n']} | {t['idea'][:150]} | {sc} | {d} | {pp} | {STATUS_EN.get(t['status'], t['status'])}{why} |")
    return f"""Members of the ensemble (index: name): {mem}.

## Current best file (trial #{best['n']}, SCORE = {best['cv']:.4f})
```python
{code}```

## History (SCORE = honest score on the selection days; Δ vs the best at that time; p = sign-flip test of the
per-day gains; a change is kept only if Δ > {a.min_gain}, p <= {a.max_p} and the unseen guard days do not get worse)
| # | idea | SCORE | Δ | p | result |
|---|---|---|---|---|---|
{chr(10).join(rows) if rows else '(no experiments yet)'}

## Your task
Propose ONE new experiment that is likely to raise SCORE, as a modification of the current best file.
Do not repeat ideas that were already tried. Answer in the required format: the IDEA line, then the complete file
in one ```python block."""


def report(state, W, log, a):
    tr = state["trials"]
    if not tr:
        log("попыток ещё нет")
        return
    base, best = tr[0], state["best"]
    cnt = {}
    for t in tr[1:]:
        cnt[t["status"]] = cnt.get(t["status"], 0) + 1
    f = lambda v: "   —   " if v is None else f"{v:.4f}"
    lines = ["", "=== ИТОГ autoresearch (сложение ансамбля)",
             f"попыток: {len(tr) - 1}  ({', '.join(f'{k} {v}' for k, v in cnt.items())})",
             f"{'#':>4}  {'SCORE':>7}  {'Δ':>8}  {'p':>5}  {'огражд.':>7}  статус / идея"]
    for t in tr:
        if t["status"] in ("база", "оставлена") or t is tr[-1]:
            lines.append(f"{t['n']:>4}  {f(t['cv']):>7}  {'' if t.get('d') is None else format(t['d'], '+.4f'):>8}  "
                         f"{'' if t.get('p') is None else format(t['p'], '.2f'):>5}  {f(t['guard']):>7}  "
                         f"{t['status']} [{t.get('model', '')}] {t['idea'][:110]}")
    lines.append(f"исходное: SCORE {base['cv']:.4f}, ограждение {base['guard']:.4f}")
    lines.append(f"лучшее:   SCORE {best['cv']:.4f} ({best['cv'] - base['cv']:+.4f}), ограждение {best['guard']:.4f} "
                 f"({best['guard'] - base['guard']:+.4f}) — попытка {best['n']}, файл {os.path.join(W, 'best.py')}")
    txt = "\n".join(lines)
    log(txt)
    with open(os.path.join(W, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    try:
        from textio import utf8_console
        utf8_console()
    except ImportError:
        pass
    main()
