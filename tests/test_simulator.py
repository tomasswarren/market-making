from __future__ import annotations

import math

import numpy as np
import pytest

from mm_acoes.data.simulator import (
    REGIME_NORMAL,
    REGIME_TOXIC,
    MarketParams,
    RegimeSwitching,
    default_intraday_u_shape,
    simulate_market,
)

# Parametros "rapidos" -- dia curto o bastante para o teste rodar em milissegundos,
# mas com taxas de chegada altas o suficiente para gerar amostra estatistica valida.
FAST_PARAMS = MarketParams(seconds_per_day=3600, n_days=10, dt=1.0)


def _binomial_tolerance(p: float, n: int, z: float = 4.0) -> float:
    return z * math.sqrt(p * (1 - p) / n)


def test_reproducibility_with_seed():
    r1 = simulate_market(FAST_PARAMS, seed=42)
    r2 = simulate_market(FAST_PARAMS, seed=42)
    assert [t.price for t in r1.trades] == [t.price for t in r2.trades]
    assert [t.aggressor_side for t in r1.trades] == [t.aggressor_side for t in r2.trades]
    assert [q.mid for q in r1.quotes] == [q.mid for q in r2.quotes]


def test_different_seeds_differ():
    r1 = simulate_market(FAST_PARAMS, seed=1)
    r2 = simulate_market(FAST_PARAMS, seed=2)
    assert [t.price for t in r1.trades] != [t.price for t in r2.trades]


def test_both_regimes_occur():
    params = MarketParams(
        seconds_per_day=3600, n_days=30, dt=1.0,
        switching=RegimeSwitching(p_normal_to_toxic=2e-3, p_toxic_to_normal=5e-3,
                                   event_day_probability=0.0),
    )
    result = simulate_market(params, seed=7)
    regimes_seen = {t.regime for t in result.trades}
    assert REGIME_NORMAL in regimes_seen
    assert REGIME_TOXIC in regimes_seen


def test_prices_are_tick_multiples():
    result = simulate_market(FAST_PARAMS, seed=3)
    tick = FAST_PARAMS.tick_size
    for trade in result.trades:
        ratio = trade.price / tick
        assert abs(ratio - round(ratio)) < 1e-6
    for quote in result.quotes:
        for price in (quote.bid, quote.ask):
            ratio = price / tick
            assert abs(ratio - round(ratio)) < 1e-6


def test_realized_daily_vol_in_plausible_range():
    params = MarketParams(seconds_per_day=23400, n_days=60, dt=2.0)
    result = simulate_market(params, seed=11)
    closes = {}
    for ts, day, f in result.fundamental:
        closes[day] = f
    values = [closes[d] for d in sorted(closes)]
    log_returns = np.diff(np.log(values))
    realized_vol = float(np.std(log_returns))
    # tolerancia generosa: U-shape e saltos amplificam a vol nominal, mas nao
    # deve fugir por uma ordem de grandeza do daily_vol alvo.
    assert params.daily_vol * 0.5 < realized_vol < params.daily_vol * 2.5


def test_average_spread_near_target_in_normal_regime():
    result = simulate_market(FAST_PARAMS, seed=5)
    normal_quotes = [q for q in result.quotes if q.regime == REGIME_NORMAL]
    assert len(normal_quotes) > 20
    avg_half_spread_bps = np.mean([q.half_spread for q in normal_quotes]) / FAST_PARAMS.s0 * 10000 * 2
    target = FAST_PARAMS.base_spread_bps
    assert target * 0.5 < avg_half_spread_bps < target * 1.5


def test_toxic_regime_spread_wider_than_normal():
    result = simulate_market(FAST_PARAMS, seed=5)
    normal_spreads = [q.half_spread for q in result.quotes if q.regime == REGIME_NORMAL]
    toxic_spreads = [q.half_spread for q in result.quotes if q.regime == REGIME_TOXIC]
    if toxic_spreads:
        assert np.mean(toxic_spreads) > np.mean(normal_spreads)


def test_intraday_u_shape_function_is_higher_at_edges():
    assert default_intraday_u_shape(0.0) > default_intraday_u_shape(0.5)
    assert default_intraday_u_shape(1.0) > default_intraday_u_shape(0.5)
    assert default_intraday_u_shape(0.0) == pytest.approx(default_intraday_u_shape(1.0))


def test_intraday_u_shape_increases_trade_rate_near_open_close():
    result = simulate_market(FAST_PARAMS, seed=9)
    edge = [t for t in result.trades if (t.timestamp % FAST_PARAMS.seconds_per_day) / FAST_PARAMS.seconds_per_day < 0.1
            or (t.timestamp % FAST_PARAMS.seconds_per_day) / FAST_PARAMS.seconds_per_day > 0.9]
    mid = [t for t in result.trades if 0.45 < (t.timestamp % FAST_PARAMS.seconds_per_day) / FAST_PARAMS.seconds_per_day < 0.55]
    edge_rate = len(edge) / (0.2 * FAST_PARAMS.seconds_per_day * FAST_PARAMS.n_days)
    mid_rate = len(mid) / (0.1 * FAST_PARAMS.seconds_per_day * FAST_PARAMS.n_days)
    assert edge_rate > mid_rate


def test_noise_trader_side_is_roughly_50_50():
    result = simulate_market(FAST_PARAMS, seed=13)
    noise_trades = [t for t in result.trades if t.trader_type == "noise"]
    assert len(noise_trades) > 100
    buys = sum(1 for t in noise_trades if t.aggressor_side == "buy")
    p_buy = buys / len(noise_trades)
    tol = _binomial_tolerance(0.5, len(noise_trades))
    assert abs(p_buy - 0.5) < tol


def test_informed_trader_alignment_matches_signal_precision():
    result = simulate_market(FAST_PARAMS, seed=17)
    for regime_name in (REGIME_NORMAL, REGIME_TOXIC):
        informed = [t for t in result.trades if t.trader_type == "informed" and t.regime == regime_name]
        if len(informed) < 50:
            continue
        matches = sum(
            1 for t in informed
            if (t.aggressor_side == "buy") == (t.fundamental_at_trade >= t.mid_before)
        )
        p_match = matches / len(informed)
        expected = FAST_PARAMS.regimes[regime_name].signal_precision
        tol = _binomial_tolerance(expected, len(informed))
        assert abs(p_match - expected) < tol


def test_event_day_forces_toxic_within_scheduled_window_only():
    switching = RegimeSwitching(
        p_normal_to_toxic=0.0, p_toxic_to_normal=1.0,
        event_day_probability=1.0, event_window_start_frac=0.5,
        event_window_duration_frac=0.1,
    )
    params = MarketParams(seconds_per_day=3600, n_days=5, dt=1.0, switching=switching)
    result = simulate_market(params, seed=23)
    toxic_trades = [t for t in result.trades if t.regime == REGIME_TOXIC]
    assert len(toxic_trades) > 0
    for t in toxic_trades:
        tau = (t.timestamp % params.seconds_per_day) / params.seconds_per_day
        assert 0.5 <= tau < 0.6
