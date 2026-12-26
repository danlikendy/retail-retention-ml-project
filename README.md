# Retail retention · Predicting declining purchase activity

E-commerce book: **1 300** customers, four tables (profile, revenue by period, time on site, 3-month profit). Target is purchase activity: **«Снизилась»** vs **«Прежний уровень»** — **38.3% / 61.7%**. The retain team wants who is slipping **and** still worth a coupon.

Live write-up: **[danlikendy.github.io/retail-retention-ml-project](https://danlikendy.github.io/retail-retention-ml-project/)**

F1 on the decline class is the score I care about. Accuracy on a 62% majority is cheap.

---

## Problem

The segmentation step combines predicted decline risk with historical profit. A high risk score alone does not show that a coupon changes customer behaviour.

The earlier run produced NaN for all four CV scores because F1 used a numeric positive label with string targets. Its KNN result cannot establish a winner. The revised notebook scores `Снизилась` explicitly, fails on invalid scores and looks up the matching probability column. Re-run before quoting performance.

## What I shipped

| Piece | Choice |
|---|---|
| Target | decline = `Снизилась` |
| Prep | `ColumnTransformer`: scale nums, OHE cats |
| Models | kNN, tree, logreg, SVC — GridSearchCV, 5-fold |
| Segments | 70th pct risk × 70th pct profit |
| Explain | SHAP on the fitted pipeline |


## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

Notebook (join → grids → SHAP → buckets): `notebooks/eda_and_training.ipynb`. CSVs sit in the **repo root**. Run the kernel with cwd = root, or the first cell also looks in `/datasets/`.

More: [docs/RUN.md](docs/RUN.md) · [docs/API.md](docs/API.md)

## Layout

```
src/           decline flag, risk×profit segments
tests/
notebooks/     full training path
market_*.csv, money.csv
```

---

Artem Tsygantsov · [tsygantsov.ru](https://tsygantsov.ru) · MIT
