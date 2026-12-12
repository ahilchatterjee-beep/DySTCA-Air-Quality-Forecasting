# Revision verification and provenance

Base repository commit [3501b735](https://github.com/ahilchatterjee-beep/DySTCA-Air-Quality-Forecasting/commit/3501b735ac7cff1c61cf0d28d716108e4c8ce997).

## Scope

The CPU verification used short runs on the two source CSVs. It exercised the primary Delhi model, graph search, five seeds, the full model and five architectural variants, four comparison models, Greek training and latency measurement. The Delhi model has 262,336 trainable parameters. Full training on the revised pipeline remains pending. Smoke scores have no role in the manuscript tables.

## Historical records

- The Kaggle console log contains 100 epochs for each of five seeds and the displayed test MAEs 31.86, 31.73, 31.76, 31.75 and 31.62. The mean of these rounded values is 31.744 and the sample standard deviation is 0.086 µg/m³. The log establishes the displayed results. It leaves the exact historical graph metadata unresolved.
- Legacy local prediction files give 32.107 ± 0.223 µg/m³. The corresponding development configuration used one epoch. The checkpoints contain weights without an epoch field.
- The available ablation log ends after the full model (test MAE 31.88). The historical five component-removal scores lack corresponding completed logs in that record. The revised commands produce new measurements. Earlier prose tables and plotting constants do not constitute training records.
- The saved wind-conditioned reproduction has validation MAE 14.9735 and test MAE 31.5273. The manuscript's historical validation MAE is 14.99. These are separate runs.
- The legacy Greek native three-hour trial used eight forecast steps. The paper uses hourly interpolation and 24 leads. The new Greek route follows the hourly specification. Its smoke test does not establish the historical Greek scores.

## Statistical checks

The three archived Delhi prediction sets reproduce the mean ranks 1.4375, 2.0417 and 2.5208. The two auxiliary sets compare attention with concatenation under self-loop connectivity. The daily Wilcoxon MAE p-value is approximately 0.0369 before correction and 0.0739 after correction for two metrics. All eight recalculated bootstrap intervals include zero. Their endpoints differ slightly from the manuscript. For example, the 24-hour MAE interval recomputes as [−0.0101, 0.3765] versus [−0.0102, 0.3775] in Table 10. Use the generated statistics file when reconciling numerical precision.

The seasonal analysis reproduces the observed standard deviations 30.45 and 65.86 µg/m³ and fixed-baseline MAEs 15.65 and 33.02 µg/m³. This comparison measures a distribution shift across periods. It does not isolate the causal effect of seasonality on the separately trained models.

