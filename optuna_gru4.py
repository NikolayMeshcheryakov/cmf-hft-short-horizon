"""Optuna для gru4: подбор настроек сети на коротком трейне, каждая попытка — отдельный запуск gru4.py.

Протокол попытки — как сравнение вариантов gru4 15.11 (run_gru4_abl.ps1): трейн 60 дней до 30.04, 1 сид,
оценка на днях ранней остановки внутренней проверки (каждый 3-й день, все точки). Валидация не используется.
Первая попытка — текущие настройки gru4 (точка отсчёта в тех же условиях).

Подбираем 5 настроек (остальное как в gru4):
  --lr          шаг обучения, 1e-4 … 1e-3 (лог-шкала)
  --epochs      длина косинусного спада: 4, 5, 6, 8, 10 (короткий спад gru4e5 выглядел лучше)
  --hidden      размер GRU: 128, 192, 256, 320
  --chunk       длина куска при обучении (шагов по 500 мс): 100, 200, 400
  --ple-bins    корзин кусочно-линейного кодирования: 0, 16, 32

Состояние — в results/optuna_gru4.db: после остановки запуск продолжает с того же места.
Сети попыток удаляются (кроме лучшей). Прогнозы не сохраняются (--no-predict).

  py -3.13 optuna_gru4.py --hours 8                 # сколько успеет за 8 часов
  py -3.13 optuna_gru4.py --trials 12
  py -3.13 optuna_gru4.py --show                    # таблица попыток без запуска
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = {"lr": 3e-4, "epochs": 10, "hidden": 256, "chunk": 200, "ple_bins": 32}


def run_trial(a, num, p, log):
    tag = f"opt4_{num:03d}"
    mdir = os.path.join(a.work_models, tag)
    cmd = [sys.executable, os.path.join(HERE, "gru4.py"), "--stage", "int", "--no-predict",
           "--train-days", str(a.train_days), "--seeds", "0", "--tag", tag, "--models", mdir,
           "--workers", str(a.workers), "--lr", f"{p['lr']:.6g}", "--epochs", str(p["epochs"]),
           "--patience", str(max(2, p["epochs"] // 3)), "--hidden", str(p["hidden"]), "--chunk", str(p["chunk"]),
           "--ple-bins", str(p["ple_bins"])]
    if a.drop:
        cmd += ["--drop"] + a.drop
    t0 = time.time()
    log(f"--- попытка {num}: {json.dumps(p)}  {time.strftime('%H:%M')}")
    with open(os.path.join(a.logs, f"{tag}.txt"), "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.trial_timeout, check=False)
    meta = os.path.join("results", f"{tag}_int_meta.json")
    if r.returncode != 0 or not os.path.isfile(meta):
        log(f"    ошибка (код {r.returncode}) — см. {os.path.join(a.logs, tag + '.txt')}")
        return None, tag
    with open(meta) as f:
        sc = float(json.load(f)["es_score"])
    log(f"    оценка {sc:.4f}  ({(time.time() - t0) / 60:.0f} мин)")
    return sc, tag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=0, help="сколько попыток в этом запуске (0 — по времени)")
    ap.add_argument("--hours", type=float, default=8.0, help="не начинать новую попытку позже этого срока")
    ap.add_argument("--train-days", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--trial-timeout", type=int, default=3 * 3600)
    ap.add_argument("--drop", nargs="*", default=None)
    ap.add_argument("--work-models", default=r"D:\hft\optuna_gru4_models")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    os.makedirs("results", exist_ok=True)
    a.logs = os.path.join("results", "optuna_gru4_logs")
    os.makedirs(a.logs, exist_ok=True)
    logp = os.path.join("results", "optuna_gru4_log.txt")

    def log(s):
        print(s, flush=True)
        with open(logp, "a", encoding="utf-8") as f:
            f.write(s + "\n")

    st = optuna.create_study(study_name="gru4", storage="sqlite:///" + os.path.join("results", "optuna_gru4.db"),
                             direction="maximize", load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=4, n_startup_trials=4))
    done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if a.show:
        for t in sorted(done, key=lambda t: -t.value):
            print(f"{t.number:3d}  {t.value:.4f}  {json.dumps(t.params)}")
        return
    if not st.trials:
        st.enqueue_trial(DEFAULT)                   # точка отсчёта: текущие настройки gru4
    t_end = time.time() + a.hours * 3600
    best = max((t.value for t in done), default=float("-inf"))
    n = 0
    log(f"=== optuna gru4 {time.strftime('%d.%m %H:%M')}: уже готово {len(done)}, трейн {a.train_days} дней, 1 сид")
    while (a.trials == 0 or n < a.trials) and time.time() < t_end:
        tr = st.ask()
        p = {"lr": tr.suggest_float("lr", 1e-4, 1e-3, log=True),
             "epochs": tr.suggest_categorical("epochs", [4, 5, 6, 8, 10]),
             "hidden": tr.suggest_categorical("hidden", [128, 192, 256, 320]),
             "chunk": tr.suggest_categorical("chunk", [100, 200, 400]),
             "ple_bins": tr.suggest_categorical("ple_bins", [0, 16, 32])}
        try:
            sc, tag = run_trial(a, tr.number, p, log)
        except subprocess.TimeoutExpired:
            sc, tag = None, f"opt4_{tr.number:03d}"
            log(f"    дольше {a.trial_timeout // 60} мин — попытка снята")
        mdir = os.path.join(a.work_models, tag)
        if sc is None:
            st.tell(tr, state=optuna.trial.TrialState.FAIL)
        else:
            st.tell(tr, sc)
            if sc > best:
                best = sc
                for d in os.listdir(a.work_models) if os.path.isdir(a.work_models) else []:
                    if d != tag:
                        shutil.rmtree(os.path.join(a.work_models, d), ignore_errors=True)
                with open(os.path.join("results", "optuna_gru4_best.json"), "w") as f:
                    json.dump({"score": sc, "trial": tr.number, "params": p, "train_days": a.train_days}, f, indent=1)
                log(f"    ЛУЧШАЯ пока: {sc:.4f}")
                mdir = None
        if mdir:
            shutil.rmtree(mdir, ignore_errors=True)
        n += 1
    done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
    log(f"\n=== итог: попыток {len(done)}")
    base = next((t for t in done if all(t.params.get(k) == v for k, v in DEFAULT.items())), None)
    for t in sorted(done, key=lambda t: -t.value)[:10]:
        mark = "  ← текущие настройки gru4" if base is not None and t.number == base.number else ""
        log(f"  {t.number:3d}  {t.value:.4f}  {json.dumps(t.params)}{mark}")
    if base is not None and done:
        b = max(done, key=lambda t: t.value)
        log(f"лучшая против текущих настроек: {b.value - base.value:+.4f} (на днях ранней остановки, 1 сид, {a.train_days} дней)")


if __name__ == "__main__":
    from textio import utf8_console
    utf8_console()
    main()
