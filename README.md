# Retail retention | Six signals of declining activity

[Read the study and try the model](https://danlikendy.github.io/retail-retention-ml-project/) · [Model artifact](docs/model.json) · [Training code](scripts/benchmark.mjs)

On a held-out subset of 261 customer profiles, the model flagged 90 customers, including 81 of 100 recorded declines. It missed 19 and produced 9 false alarms.

| Test metric | Logistic regression |
|---|---:|
| F1 for decline | 0.853 |
| Precision / recall | 0.900 / 0.810 |
| ROC-AUC | 0.917 |
| Brier score | 0.099 |

The always-positive baseline scores 0.554 F1. Results describe one stratified random split of an already explored dataset. No future observation window or causal campaign effect is established.

## Reproduce the browser model

Run from the repository root with Node.js 20+ and no external packages.

```sh
node scripts/benchmark.mjs --check
```

The script reads the fixed column layout of `market_file.csv`. It checks unique customers and labels, shuffles each class using seed 42 and reserves disjoint fit/validation/test sets of 778/261/261. Only training rows determine means and standard deviations. The fit uses 1,200 full-batch gradient steps at 0.25 on logistic loss with an L2 penalty on slopes. Validation selects the highest threshold among F1 ties. The test labels enter only the final metrics after stratification.

Run without `--check` to regenerate the JSON. The static demo embeds a copy of that object for offline scoring. Refresh it when retraining.

## Extended analysis

The [exploratory notebook](notebooks/eda_and_training.ipynb) uses additional tables and a separate model comparison. The earlier string-label scorer returned undefined scores. Its historical KNN results do not establish a winner. The corrected comparison and SHAP analysis require a fresh run. See [Python setup](docs/RUN.md) and [helpers](docs/API.md).
