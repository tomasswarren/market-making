from __future__ import annotations

import math

import numpy as np

from mm_acoes.data.simulator import MarketParams, simulate_market
from mm_acoes.strategy.avellaneda_stoikov import ASParams
from mm_acoes.backtest.synthetic_backtest import run_as_backtest

# k=65 produz um half-spread (~0.015-0.02) competitivo com o spread de mercado
# do FAST_PARAMS (media ~0.0126) -- necessario para o dealer efetivamente ser
# preenchido; k=1.5 do exemplo classico do paper daria um spread ~50x mais
# largo que o mercado simulado e o dealer nunca seria tocado (ver exploracao
# numerica que motivou esta escolha).
FAST_PARAMS = MarketParams(seconds_per_day=3600, n_days=10, dt=1.0)


def test_backtest_smoke_runs_and_returns_finite_pnl():
    result = simulate_market(FAST_PARAMS, seed=61)
    params = ASParams(sigma=0.6, gamma=0.005, k=65.0, A=300.0, T=1.0)
    bt = run_as_backtest(result, params, quote_size=100.0)

    assert math.isfinite(bt.transaction_pnl)
    assert math.isfinite(bt.inventory_pnl)
    assert math.isfinite(bt.total_pnl)
    assert len(bt.inventory_history) > 0
    assert len(bt.quote_history) > 0


def test_backtest_actually_gets_filled_when_spread_is_competitive():
    result = simulate_market(FAST_PARAMS, seed=61)
    params = ASParams(sigma=0.6, gamma=0.005, k=65.0, A=300.0, T=1.0)
    bt = run_as_backtest(result, params, quote_size=100.0)
    non_zero_inventory = [inv for _, inv in bt.inventory_history if inv != 0.0]
    assert len(non_zero_inventory) > 0


def test_higher_gamma_reduces_mean_absolute_inventory():
    result = simulate_market(FAST_PARAMS, seed=61)
    low_control = ASParams(sigma=0.6, gamma=0.0002, k=65.0, A=300.0, T=1.0)
    high_control = ASParams(sigma=0.6, gamma=0.02, k=65.0, A=300.0, T=1.0)

    bt_low = run_as_backtest(result, low_control, quote_size=100.0)
    bt_high = run_as_backtest(result, high_control, quote_size=100.0)

    mean_abs_inv_low = np.mean(np.abs([inv for _, inv in bt_low.inventory_history]))
    mean_abs_inv_high = np.mean(np.abs([inv for _, inv in bt_high.inventory_history]))

    assert mean_abs_inv_high < mean_abs_inv_low


def test_quote_history_bid_always_below_ask():
    result = simulate_market(FAST_PARAMS, seed=61)
    params = ASParams(sigma=0.6, gamma=0.005, k=65.0, A=300.0, T=1.0)
    bt = run_as_backtest(result, params, quote_size=100.0)
    for _, bid, ask in bt.quote_history:
        assert bid < ask
