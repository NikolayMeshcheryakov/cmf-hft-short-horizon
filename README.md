# Short-horizon return prediction for Binance perpetuals (CMF HFT, task 2)

Every 500 ms the model predicts the log-return of the mid price of BTCUSDT, ETHUSDT, SOLUSDT and 1000PEPEUSDT
perpetuals over 500 ms, 2 s and 8 s (each horizon starts 10 ms after the prediction time).

## Result

Validation 2026-07-15 … 2026-09-14 (62 days), mean daily Pearson over the 12 instrument × horizon cells:

| | score |
|---|---|
| Organizers' baseline (OLS on order-book imbalance) | 0.1838 |
| LightGBM on hand-built features | 0.2307 |
| **Submitted ensemble (9 models)** | **0.2576** |

| | 500 ms | 2 s | 8 s |
|---|---|---|---|
| BTC | 0.3331 | 0.2926 | 0.2344 |
| ETH | 0.3112 | 0.2611 | 0.1921 |
| SOL | 0.3042 | 0.2819 | 0.2263 |
| 1000PEPE | 0.2557 | 0.2317 | 0.1668 |

## How to run

```
uv sync
uv run python predict.py --data-dir <DIR> --date <YYYY-MM-DD> --out <PATH>.parquet
```

- `<DIR>` must contain the requested day and the previous day (used for warm-up). Each day is an independent run.
- Output: `ts, instrument, pred_500ms, pred_2s, pred_8s`, 4 × 172,800 rows.
- `model.json` in the repository root is the ensemble; `--model <path>` selects another one.
- Runs on CPU: about 40 minutes per day on a 10-core laptop, ~250 MB of weights. Optional: `GRU4T_DEVICE=cuda`
  runs the torch networks on a GPU.
- Dependencies are pinned in `pyproject.toml` / `uv.lock`; torch is the CPU build from download.pytorch.org.
- `common.py` is the organizers' file, unchanged.

## Ensemble

Weighted average of 9 models; each model's forecast is divided by its prediction scale, and the weights are chosen
separately for each of the 12 cells.

| Model | Validation, alone |
|---|---|
| LightGBM, 185 features (base … v7), up to 5M rows | 0.2424 |
| Ridge, 105 features | 0.2213 |
| gru3: GRU 2×256 on the 105-feature sequence, two seed pairs | 0.2444 / 0.2446 |
| gru4e5: GRU with binned inputs (piecewise-linear encoding, 32 bins) and attention between the 4 coins, 5 epochs | 0.2532 |
| gru4o6: the same, settings from Optuna (2×128, 6 epochs) | 0.2530 |
| gru4v7: gru4 with a second feature block (v7) | 0.2398 |
| gru4tcn: GRU + causal convolution (designed by an AI agent) | 0.2535 |
| gru4lstm: GRU + slow LSTM (designed by an AI agent) | 0.2541 |

- **Features.** Order book (imbalance at several depths, microprice, queue depletion and refill), trade flow,
  lead–lag from other markets (USD1 / USDC spot, other perpetuals), basis and stablecoin rates, volatility.
  Stale quotes (older than 1 s) are never used as current; every cross-market feature has an availability flag.
- **Networks** run over the whole day with a carried state; at time t they use only rows ≤ t.
  gru3, gru4e5 and gru4o6 run in numpy; the agent networks and gru4v7 run in torch on CPU.

## Evaluation protocol

```
            15.09.2025 … 30.04 | 01.05 … 14.07 | 15.07 … 14.09 | after 14.09
1. inner:   [===== train =====]|[== choose ==] |               |
2. valid:   [=========== train ===========]    |[== score ==]  |
3. final:   [================= train =====================]    |[ organizers' test ]
```

1. Features, hyperparameters and ensemble weights are chosen on the inner holdout (May – mid-July).
   Weights are cross-fitted: chosen on even days, checked on odd days, and vice versa.
2. The same models are retrained up to 14.07 and scored once on the full validation (62 days, every point).
   This gives 0.2576. Validation is never used for any choice.
3. The submitted models are retrained on train + validation (to 14.09), as the rules allow, with the same weights.
   They have no own score by construction.

## Causality

Checked with the organizers' procedure: the day is computed in full and again with the data cut at random and
critical moments T; predictions for t ≤ T must match bit for bit. Done for every feature and for the final ensemble
on 2026-09-10, including the start of the day and hour boundaries (`causality_check.py`).

## Repository layout

- Prediction: `predict.py`, `common.py`, `features*.py`, `feature_lab.py` (sandbox for the agent's features),
  `fversion.py`, `gru3np.py`, `gru4np.py` (numpy networks), `gru4t.py` (torch networks), `ple.py`, `textio.py`.
- Weights: `model.json` (ensemble) and the member model folders.
- Training and research: `cache.py` (feature cache), `experiment.py` (LightGBM / ridge), `gru3.py`, `gru4.py`
  (networks), `ensemble.py` (weights), `causality_check.py`, `optuna_gru4.py`, agent scripts.
