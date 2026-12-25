"""How much apparent skill appears when the target year leaks into predictor selection?

Synthetic data: the candidate predictors are pure noise, so true skill is zero.
"""
import numpy as np

import seasonal_verify as sv

rng = np.random.default_rng(5)
YEARS, CANDIDATES, TRIALS = 30, 40, 40
leaky, honest = [], []
for _ in range(TRIALS):
    y, x = rng.normal(size=YEARS), rng.normal(size=(YEARS, CANDIDATES))
    cat, lo, hi = sv.loyo_categories(y)

    def best(rows):
        return np.argmax([abs(np.corrcoef(x[rows, j], y[rows])[0, 1]) for j in range(CANDIDATES)])

    everything = np.arange(YEARS)
    m, s, d = sv.loyo_regression(x[:, best(everything)], y)
    leaky.append(sv.rpss(sv.tercile_probabilities(m, s, d, lo, hi), cat))
    p = np.empty((YEARS, 3))
    for k in everything:
        m, s, d = sv.loyo_regression(x[:, best(np.delete(everything, k))], y)
        p[k] = sv.tercile_probabilities(m[k], s[k], d, lo[k], hi[k])
    honest.append(sv.rpss(p, cat))
print("Predictors are noise; true skill is zero.")
print(f"selection using all years:       mean RPSS {np.mean(leaky):+.3f}")
print(f"selection repeated in each fold: mean RPSS {np.mean(honest):+.3f}")
