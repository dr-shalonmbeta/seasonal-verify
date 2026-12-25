"""Ranked probability scores, reliability and year-block bootstrap."""
import numpy as np


def loyo_categories(observed):
    """Tercile category (0, 1, 2) of each year, with thresholds from the other years.

    Returns categories, lower thresholds, upper thresholds; NaN observations give category -1.
    """
    y = np.asarray(observed, float)
    lo, hi = np.empty_like(y), np.empty_like(y)
    for k in range(y.shape[0]):
        lo[k], hi[k] = np.quantile(np.delete(y, k, axis=0), [1 / 3, 2 / 3], axis=0)
    cat = (y > lo).astype(int) + (y > hi)
    return np.where(np.isfinite(y) & np.isfinite(lo), cat, -1), lo, hi


def rps(prob, category):
    """Ranked probability score; NaN where the category is missing (-1)."""
    prob, category = np.asarray(prob, float), np.asarray(category)
    if not np.allclose(np.nansum(prob, axis=-1)[category >= 0], 1):
        raise ValueError("probabilities must sum to one")
    k = np.arange(prob.shape[-1])
    observed_cdf = (category[..., None] <= k).astype(float)
    s = ((np.cumsum(prob, axis=-1) - observed_cdf) ** 2).sum(-1)
    return np.where(category >= 0, s, np.nan)


def rpss(prob, category, axis=None):
    """Skill against equal-odds climatology: 1 is perfect, 0 matches climatology."""
    reference = np.full(np.shape(prob), 1 / np.shape(prob)[-1])
    return 1 - np.nanmean(rps(prob, category), axis) / np.nanmean(rps(reference, category), axis)


def bootstrap_rpss(prob, category, n_boot=1000, level=0.95, seed=0):
    """Percentile interval for pooled RPSS, resampling whole years.

    Stations within a year share the same climate anomaly and are not independent.
    """
    rng = np.random.default_rng(seed)
    prob, category = np.asarray(prob), np.asarray(category)
    f = rps(prob, category)
    r = rps(np.full(prob.shape, 1 / prob.shape[-1]), category)
    axes = tuple(range(1, f.ndim))
    fs, rs = np.nansum(f, axes), np.nansum(r, axes)
    i = rng.integers(0, fs.size, (n_boot, fs.size))
    boot = 1 - fs[i].sum(1) / rs[i].sum(1)
    return np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])


def reliability_table(prob, category, which, bins=5):
    """Rows of (mean forecast probability, observed frequency, count) for one category."""
    p = np.asarray(prob)[..., which].ravel()
    c = np.asarray(category).ravel()
    p, hit = p[c >= 0], (c[c >= 0] == which)
    b = np.minimum((p * bins).astype(int), bins - 1)
    return np.array([[p[b == j].mean(), hit[b == j].mean(), (b == j).sum()]
                     for j in range(bins) if (b == j).any()])
