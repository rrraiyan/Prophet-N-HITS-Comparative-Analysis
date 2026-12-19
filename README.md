# Prophet vs N-HiTS on Adobe (ADBE) stock

A Jupyter notebook that forecasts Adobe's daily adjusted close price with Prophet and with N-HiTS (a neural forecasting model, via the `darts` library), and compares both against a persistence baseline (tomorrow's price = today's price).

[![CI](https://github.com/rrraiyan/Prophet-N-HITS-Comparative-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/rrraiyan/Prophet-N-HITS-Comparative-Analysis/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Method

- Data: ADBE daily prices from the Kaggle dataset [paultimothymooney/stock-market-data](https://www.kaggle.com/datasets/paultimothymooney/stock-market-data). The notebook downloads only `ADBE.csv` (about 0.9 MB); no Kaggle account is needed.
- Split: train 2014 to 2017, validation 2018, test 2019.
- Prophet: log-transformed prices, US holidays, an added quarterly seasonality, and lag, moving-average and volatility regressors. 20 Optuna trials tune the prior scales and seasonality mode.
- N-HiTS: log-transformed, scaled prices, 60-day output window. 50 Optuna trials tune the architecture, dropout, batch size and learning rate, with up to 100 epochs per trial.
- Evaluation on the 2019 test set: rolling 1-step-ahead forecasts, and static forecasts at horizons from 7 to 250 days, scored by RMSE, MAE and MAPE in dollars.

## Results

These numbers are the committed outputs of `Prophet_N-HITS_Comparison.ipynb` (results cell near the end).

Rolling 1-step-ahead forecasts on 2019:

| Model | RMSE ($) | MAE ($) | MAPE (%) |
|---|---|---|---|
| Persistence | 4.14 | 3.08 | 1.11 |
| Prophet (with regressors) | 5.41 | 4.05 | 1.44 |
| N-HiTS | 9.43 | 7.40 | 2.57 |

Static forecasts, RMSE ($) by horizon:

| Horizon | N-HiTS | Prophet | Persistence |
|---|---|---|---|
| 7 days | **6.77** | 10.44 | 7.39 |
| 30 days | **13.49** | 13.83 | 20.22 |
| 60 days | **17.05** | 17.33 | 28.17 |
| 90 days | 22.69 | **16.47** | 36.60 |
| 180 days | 34.47 | **16.92** | 51.86 |
| 250 days | 38.61 | **20.99** | 56.84 |

What the numbers say:

- For next-day prediction, neither model beats the persistence baseline.
- N-HiTS has lower RMSE than Prophet up to 60 days, its training output window. The margin is 35% at 7 days and shrinks to 2.5% at 30 days and 1.6% at 60 days.
- From 90 days on, Prophet's RMSE is lower, and N-HiTS errors grow much faster with horizon (6.77 to 38.61 between 7 and 250 days, against 10.44 to 20.99 for Prophet).

The notebook's last section discusses why, and the limits of a four-year training window.

### Reproducing the numbers

`requirements.txt` pins the library versions that produced the committed outputs. A full re-run with them (Python 3.12, Windows, CPU) gave the same N-HiTS and persistence numbers as the tables above. Keep the pins: newer versions of darts and PyTorch train N-HiTS differently, and with darts 0.48 and PyTorch 2.15 the rolling N-HiTS RMSE came out at $22.54 instead of $9.43.

Prophet's Optuna search is not seeded, so Prophet's numbers change from run to run. For example, its 30-day static RMSE was 13.83 in the committed run and 15.86 in one re-run.

## Quickstart

You need Python 3.12 and Git. The notebook was last run with the versions pinned in `requirements.txt`.

Windows (PowerShell):

```powershell
git clone https://github.com/rrraiyan/Prophet-N-HITS-Comparative-Analysis.git
cd Prophet-N-HITS-Comparative-Analysis
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook Prophet_N-HITS_Comparison.ipynb
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

macOS / Linux:

```bash
git clone https://github.com/rrraiyan/Prophet-N-HITS-Comparative-Analysis.git
cd Prophet-N-HITS-Comparative-Analysis
python3.12 -m venv .venv
source .venv/bin/activate
# Linux only: install the CPU build of PyTorch first to skip the large CUDA download
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook Prophet_N-HITS_Comparison.ipynb
```

Open `Prophet_N-HITS_Comparison.ipynb` to read the results with their outputs and charts. `Prophet_N-HITS_Comparison_cleaned.ipynb` has the same code with the outputs removed. No API keys are needed.

### Runtime

A full run tunes 20 Prophet trials and 50 N-HiTS trials (up to 100 epochs each, with a 2-hour cap on the N-HiTS search) and then trains the final models, all on CPU. On a 16-core Windows PC the full run took about 27 minutes, after about 10 minutes of `pip install`.

To check that everything runs end to end in a few minutes, use the short settings. They only cut the tuning, so the metrics will not match the committed ones.

```powershell
# Windows (PowerShell)
$env:PROPHET_TRIALS="2"; $env:NHITS_TRIALS="2"; $env:NHITS_EPOCHS="2"
jupyter nbconvert --to notebook --execute Prophet_N-HITS_Comparison.ipynb --output-dir smoke_run
```

```bash
# macOS / Linux
PROPHET_TRIALS=2 NHITS_TRIALS=2 NHITS_EPOCHS=2 jupyter nbconvert --to notebook --execute Prophet_N-HITS_Comparison.ipynb --output-dir smoke_run
```

The short run took about 2 minutes on a 16-core Windows PC. In PowerShell the `$env:` settings stay in place until the window is closed, so open a new window before a full run. The CI workflow runs the same short settings on Linux, Windows and macOS for every push.

## Files

- `Prophet_N-HITS_Comparison.ipynb`: the analysis, with outputs.
- `Prophet_N-HITS_Comparison_cleaned.ipynb`: the same notebook without outputs.
- `requirements.txt`: pinned dependencies.
- A run writes the tuned parameters, saved models, `final_results_robust.csv` and the PNG charts to the repository folder. `.gitignore` excludes them.

## Notes

- The dataset's Kaggle licence field reads "Other (specified in description)" and the description gives no terms, so the data is downloaded at run time and not stored in this repository.
- Prophet's cross-validation starts one worker process per CPU core. If a Prophet cell fails with `BrokenProcessPool`, the workers ran out of memory. Setting `OPENBLAS_NUM_THREADS=1` before starting Jupyter (`$env:OPENBLAS_NUM_THREADS="1"` in PowerShell, `export OPENBLAS_NUM_THREADS=1` in bash) fixed it on the 16-core test machine.
- This is a modelling comparison on one stock and one year of test data, not investment advice.

## License

MIT. See [LICENSE](LICENSE).

Author: Raiyan Razi Rahman ([@rrraiyan](https://github.com/rrraiyan))
