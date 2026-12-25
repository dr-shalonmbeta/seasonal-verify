"""Leave-one-year-out calibration of a forecast predictor."""
import numpy as np
from scipy.stats import t as student_t


def loyo_regression(predictor, observed):
    """Regress observations on a predictor, excluding each target year from its own fit.

    Arrays are (years, ...); each trailing position is fitted separately.
    Returns predictive mean, predictive scale and degrees of freedom.
    """
    x, y = np.asarray(predictor, float), np.asarray(observed, float)
    if x.shape != y.shape:
        raise ValueError("predictor and observed must have the same shape")
    n = x.shape[0] - 1
    if n < 4:
        raise ValueError("at least five years are required")
    mean, scale = np.empty_like(y), np.empty_like(y)
    for k in range(n + 1):
        keep = np.arange(n + 1) != k
        xt, yt = x[keep], y[keep]
        xm, ym = xt.mean(0), yt.mean(0)
        sxx = ((xt - xm) ** 2).sum(0)
        slope = ((xt - xm) * (yt - ym)).sum(0) / sxx
        resid = yt - ym - slope * (xt - xm)
        mean[k] = ym + slope * (x[k] - xm)
        scale[k] = np.sqrt((resid**2).sum(0) / (n - 2) * (1 + 1 / n + (x[k] - xm) ** 2 / sxx))
    return mean, scale, n - 2


def tercile_probabilities(mean, scale, dof, lower, upper):
    """Probabilities of below-, near- and above-normal; categories on the last axis."""
    a = student_t.cdf((lower - mean) / scale, dof)
    b = student_t.cdf((upper - mean) / scale, dof)
    return np.stack([a, b - a, 1 - b], axis=-1)
