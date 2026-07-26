from __future__ import annotations

import numpy as np

import mm_acoes.backtest.calibration_comparison as cc
from mm_acoes.data.simulator import MarketParams, simulate_market
from mm_acoes.strategy.avellaneda_stoikov import ASParams

FAST_PARAMS = MarketParams(seconds_per_day=3600, n_days=15, dt=1.0)
NAIVE = ASParams(sigma=0.6, gamma=0.005, k=65.0, A=300.0, T=1.0)


def test_compare_naive_vs_calibrated_returns_equal_length_arrays():
    result = simulate_market(FAST_PARAMS, seed=71)
    comparison = cc.compare_naive_vs_calibrated(result, NAIVE, gamma=0.005, min_calibration_days=5)

    assert len(comparison.naive_pnls) == len(comparison.calibrated_pnls) == len(comparison.days_tested)
    assert len(comparison.days_tested) > 0
    assert np.all(np.isfinite(comparison.naive_pnls))
    assert np.all(np.isfinite(comparison.calibrated_pnls))


def test_compare_naive_vs_calibrated_does_not_assume_a_winner():
    # nao afirmamos que o calibrado sempre vence o naive -- isso e o que o
    # experimento existe para descobrir. So confirmamos que ambos os P&Ls sao
    # numeros bem formados, positivos ou negativos.
    result = simulate_market(FAST_PARAMS, seed=72)
    comparison = cc.compare_naive_vs_calibrated(result, NAIVE, gamma=0.005, min_calibration_days=5)
    assert comparison.naive_pnls.dtype.kind == "f"
    assert comparison.calibrated_pnls.dtype.kind == "f"


def test_walk_forward_never_uses_current_or_future_day_data():
    result = simulate_market(FAST_PARAMS, seed=73)

    seen_max_history_day = []
    original = cc.calibrate_as_params

    def spy(history, naive_params, gamma, window_seconds=60.0, regime=None):
        max_history_day = max((t.day for t in history.trades), default=-1)
        seen_max_history_day.append(max_history_day)
        return original(history, naive_params, gamma, window_seconds=window_seconds, regime=regime)

    cc.calibrate_as_params = spy
    try:
        comparison = cc.compare_naive_vs_calibrated(result, NAIVE, gamma=0.005, min_calibration_days=5)
    finally:
        cc.calibrate_as_params = original

    assert len(seen_max_history_day) == len(comparison.days_tested)
    for max_hist_day, test_day in zip(seen_max_history_day, comparison.days_tested):
        assert max_hist_day < test_day
