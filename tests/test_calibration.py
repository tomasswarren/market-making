from __future__ import annotations

import math

import numpy as np
import pytest

from mm_acoes.data.simulator import MarketParams, Quote, simulate_market
from mm_acoes.strategy.avellaneda_stoikov import ASParams
from mm_acoes.strategy.calibration import (
    calibrate_as_params,
    estimate_order_arrival_intensity,
    estimate_sigma_from_mid,
    observed_fill_curve,
)


def test_estimate_order_arrival_intensity_recovers_known_A_and_k():
    rng = np.random.default_rng(0)
    true_A, true_k = 140.0, 1.5
    delta = np.linspace(0.05, 0.5, 25)
    rate = true_A * np.exp(-true_k * delta) * np.exp(rng.normal(0, 0.02, size=len(delta)))

    A_hat, k_hat, r2 = estimate_order_arrival_intensity(delta, rate)
    assert A_hat == pytest.approx(true_A, rel=0.2)
    assert k_hat == pytest.approx(true_k, rel=0.2)
    assert r2 > 0.9


def test_estimate_sigma_from_mid_recovers_known_daily_vol():
    seconds_per_day = 23400.0
    window_seconds = 60.0
    n_windows = 800
    true_daily_vol = 0.02
    s0 = 30.0

    sigma_window = true_daily_vol / math.sqrt(seconds_per_day / window_seconds)
    rng = np.random.default_rng(1)
    log_returns = rng.normal(0, sigma_window, size=n_windows)
    mids = s0 * np.exp(np.cumsum(log_returns))
    mids = np.concatenate([[s0], mids])
    timestamps = np.arange(0, (n_windows + 1) * window_seconds, window_seconds)

    quotes = [Quote(timestamp=ts, publish_timestamp=ts, day=0, bid=m - 0.05, ask=m + 0.05, mid=m, regime="normal")
              for ts, m in zip(timestamps, mids)]

    sigma_hat = estimate_sigma_from_mid(quotes, window_seconds, seconds_per_day)
    expected = true_daily_vol * s0
    assert sigma_hat == pytest.approx(expected, rel=0.3)


def test_observed_fill_curve_smoke():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=51)
    delta, rate = observed_fill_curve(result.trades, params.seconds_per_day)
    assert len(delta) == len(rate)
    assert np.all(rate >= 0)


def test_calibrate_as_params_returns_finite_sane_values():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=52)
    naive = ASParams(sigma=0.6, gamma=0.1, k=1.5, A=140.0, T=1.0)

    calibrated = calibrate_as_params(result, naive, gamma=0.1, window_seconds=60.0)

    assert math.isfinite(calibrated.calibrated.sigma)
    assert math.isfinite(calibrated.calibrated.k)
    assert math.isfinite(calibrated.calibrated.A)
    assert calibrated.calibrated.sigma > 0
    assert calibrated.calibrated.k > 0
    assert calibrated.calibrated.A > 0
    assert calibrated.calibrated.gamma == 0.1
