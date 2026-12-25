import numpy as np
import pytest

import seasonal_verify as sv


def pipeline(signal, years=40, stations=30, seed=0):
    rng = np.random.default_rng(seed)
    index = rng.normal(size=(years, 1))
    obs = signal * index + np.sqrt(1 - signal**2) * rng.normal(size=(years, stations))
    cat, lo, hi = sv.loyo_categories(obs)
    m, s, d = sv.loyo_regression(np.broadcast_to(index, obs.shape), obs)
    return sv.tercile_probabilities(m, s, d, lo, hi), cat


def test_rps_hand_values():
    assert sv.rps([[1, 0, 0]], np.array([0]))[0] == 0
    assert sv.rps([[1, 0, 0]], np.array([2]))[0] == 2
    assert sv.rps([[1 / 3] * 3], np.array([1]))[0] == pytest.approx(2 / 9)


def test_climatology_has_zero_skill():
    c = np.array([0, 1, 2, 1])
    assert sv.rpss(np.full((4, 3), 1 / 3), c) == pytest.approx(0)


def test_probabilities_are_valid():
    p, _ = pipeline(0.6)
    np.testing.assert_allclose(p.sum(-1), 1)
    assert p.min() >= 0


def test_skill_with_signal_and_none_without():
    assert sv.rpss(*pipeline(0.8)) > 0.2
    assert sv.rpss(*pipeline(0.0)) < 0.02


def test_target_year_does_not_affect_its_own_fit_or_thresholds():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(20, 2)), rng.normal(size=(20, 2))
    m, s, _ = sv.loyo_regression(x, y)
    _, lo, hi = sv.loyo_categories(y)
    y2 = y.copy()
    y2[7] += 100
    m2, s2, _ = sv.loyo_regression(x, y2)
    _, lo2, hi2 = sv.loyo_categories(y2)
    for a, b in [(m, m2), (s, s2), (lo, lo2), (hi, hi2)]:
        np.testing.assert_array_equal(a[7], b[7])


def test_missing_category_is_ignored():
    p = np.array([[1.0, 0, 0], [0, 0, 1.0]])
    s = sv.rps(p, np.array([0, -1]))
    assert s[0] == 0 and np.isnan(s[1])


def test_bootstrap_brackets_estimate():
    p, c = pipeline(0.7)
    lo, hi = sv.bootstrap_rpss(p, c)
    assert lo < sv.rpss(p, c) < hi


def test_probabilities_must_sum_to_one():
    with pytest.raises(ValueError):
        sv.rps([[0.5, 0.5, 0.5]], np.array([0]))
