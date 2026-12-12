# DySTCA air-quality forecasting

This revision provides a single experiment runner for the Delhi and Greek datasets. The paper studies hourly PM₂.₅ forecasts over the next 24 hours using 168 hours of history. See [experiment provenance](EXPERIMENT_MANIFEST.json), [data checks](DATA_VALIDATION_REPORT.md) and [verification scope](FINAL_AUDIT_REPORT.md).

## Setup

Use Python 3.11 in a virtual environment. Run from the repository root.

```text
python -m pip install -r requirements.txt
python tests/test_suite.py
```

Download the [Delhi dataset](https://www.kaggle.com/datasets/sohails07/delhi-weather-and-aqi-dataset-2025) and [Greek dataset](https://www.kaggle.com/datasets/uniquetech/greek-urban-air-quality-and-health-impact-dataset). Place `delhi-weather-aqi-2025.csv` and `greek_urban_air_quality_2020_2024.csv` in `data/`. Alternatively use `--data-dir PATH` and set `DYSTCA_DATA_DIR` to that directory for the tests. Each regional command needs only its own CSV. The manifest records the hashes used for verification.

## Run experiments

```text
python run_kaggle.py --experiment all --smoke
python run_kaggle.py --experiment baseline --search
python run_kaggle.py --experiment baseline
python run_kaggle.py --experiment multiseed
python run_kaggle.py --experiment ablation
python run_kaggle.py --experiment baselines
python run_kaggle.py --experiment greece
python run_kaggle.py --experiment benchmark
```

Smoke mode takes four windows per split, trains for one epoch and skips warm-up. Its scores serve only to test the pipeline. Full runs can be expensive, particularly recursive training and station-wise SVR. Use `--batch-size` for memory limits and `--epochs` for a shorter training schedule. Both are recorded. Each invocation creates a fresh folder under `runs/` or an explicit unused `--output PATH`. A completed invocation writes `completed.json`. Discard partial results from interrupted runs.

- **baseline** trains DySTCA. The fixed-parameter route uses the reported graph decay and threshold (0.64303253 and 0.03476065). With `--search`, the Delhi primary model warms up for five epochs, restores the same warm-up weights for each of ten candidates, trains each for five epochs and selects by pooled validation R². Main training starts from warm-up weights. The new search may select a different pair.
- **multiseed** runs seeds 42, 123, 2024, 3407 and 9999 on identical chronological splits. The runner writes the mean and sample standard deviation in `multiseed/summary.json`. Use `--seed 42` for one trial.
- **ablation** accepts `--variant full`, `wo_tcn` (sequence-preserving LSTM), `wo_gat` (station-local linear projection), `wo_dynamic_graph` (symmetric nearest-neighbor distance graph with self-loops), `wo_cross_attention` (concatenation and projection), or `autoregressive`. Recursive forecasts feed each one-step prediction back in input units, keep other features at their last observed values and detach the feedback between steps. Static links use the nearest station because applying the wind-score threshold to distance alone would isolate every Delhi station.
- **baselines** supports `--model SVR`, `LSTM`, `GRU-ED` and `STGCN`. SVR fits each station and lead separately. STGCN uses row-normalized distance weights. These are new comparison experiments.
- **greece** trains a separate model using hourly data and the shared encoder. Model inputs use Greek station coordinates and wind speeds converted to km/h.
- **benchmark** times batch-one inference using a fresh model on the local device. It reports the median after five warm-up passes in a full run.

The neural experiments use AdamW, a learning rate of 0.0003, weight decay of 0.01, gradient clipping at 1, mean-normalized Huber weights proportional to 0.8 raised to the zero-based lead, and cosine warm restarts. Defaults are batch size 32, five warm-up epochs, up to 100 main epochs and patience 25. The best pooled validation R² determines the checkpoint evaluated on the test split. Outputs include a run configuration, scalers, per-lead and pooled scores, and validation and test arrays in original concentration units. Neural runs also save the loss history and best checkpoint.

## Figures and paired analyses

```text
python seasonal_analysis.py data/delhi-weather-aqi-2025.csv --output runs/season
python analyze_predictions.py PRIMARY ATTENTION CONCAT --output runs/comparison --labels Primary Attention Concatenation
```

Replace the three capitalized directory names with actual run folders. Each needs `predictions_test.npz` containing aligned `predictions` and `targets` arrays of shape (1095, 6, 24). The first also needs `history.json` or `training_history.json`. Use a fresh output folder. The seasonal command generates Figure 9 and distribution and fixed-baseline statistics. The comparison command generates loss, Taylor and residual figures, per-lead mean ranks and paired tests. It subtracts the second run's error from the third run's error. It uses non-overlapping 24, 48, 72 and 168 hour blocks for paired tests and 50,000 circular resamples per block length with seed 20261211 for percentile intervals.

The original paired comparison used two self-loop-only auxiliary runs. The revised full and concatenation models use observed wind and coordinates. Label new analyses according to the runs actually supplied. Historical prediction files and raw datasets are external to this source distribution.

