# seasonal-verify

Scores below-, near- and above-normal seasonal forecasts while keeping every verification year out of its own calibration and thresholds.

## What it does

- Leave-one-year-out regression with Student-t predictive uncertainty
- Tercile thresholds recomputed without the target year
- Ranked probability score (RPS), skill score (RPSS) and reliability tables
- Confidence intervals that resample whole years, since stations share the same season

## Example result

`examples/leakage_demo.py` chooses the best of 40 pure-noise predictors over 30 years. True skill is zero.

| Predictor chosen using | Mean RPSS |
|---|---|
| All years (leaky) | +0.097 |
| Training years only | -0.131 |

Choosing the predictor before cross-validating creates skill that does not exist.

## Limits

One predictor per location and a linear relationship. RPSS against equal odds is biased slightly low for short records. All data are synthetic.

## Install and run

```bash
python -m pip install -e ".[dev]"
pytest
python examples/leakage_demo.py
```

## Licence

MIT
