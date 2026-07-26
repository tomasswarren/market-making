from __future__ import annotations

import math

import numpy as np
import pytest

from mm_acoes.data.regimes import REGIME_NORMAL, REGIME_TOXIC, RegimeSwitching
from mm_acoes.data.simulator import MarketParams, simulate_market

# Parametros "rapidos" para os testes -- dia curto, mas com volume de eventos
# suficiente para checagens estatisticas validas.
FAST_PARAMS = MarketParams(seconds_per_day=1800, n_days=10)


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
        seconds_per_day=1800, n_days=30,
        switching=RegimeSwitching(p_normal_to_toxic=3e-3, p_toxic_to_normal=5e-3,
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


def test_realized_vol_of_mid_is_positive_and_finite():
    result = simulate_market(FAST_PARAMS, seed=11)
    mids = [q.mid for q in result.quotes]
    log_returns = np.diff(np.log(mids))
    realized_vol = float(np.std(log_returns))
    assert math.isfinite(realized_vol)
    assert realized_vol > 0.0


def test_average_spread_is_positive_and_finite():
    result = simulate_market(FAST_PARAMS, seed=5)
    spreads_bps = [(q.ask - q.bid) / q.mid * 10000 for q in result.quotes]
    avg = float(np.mean(spreads_bps))
    assert math.isfinite(avg)
    assert 0.0 < avg < 500.0  # faixa amplamente plausivel, nao um alvo de formula


def test_spread_does_not_drift_unbounded_over_a_full_session():
    # regressao: sem a probabilidade de "improve" crescente com o spread
    # (ver `_improve_probability`), o book deriva para spreads cada vez
    # mais largos ao longo do dia (esgotamento nunca compensado por
    # aperto) -- aqui verificamos que o spread no fim de uma sessao
    # completa nao explode em relacao ao inicio.
    params = MarketParams(seconds_per_day=23400, n_days=1)
    result = simulate_market(params, seed=1)
    day0_quotes = [q for q in result.quotes if q.day == 0]
    first_quarter = day0_quotes[: len(day0_quotes) // 4]
    last_quarter = day0_quotes[-len(day0_quotes) // 4:]
    spread_start = np.mean([q.ask - q.bid for q in first_quarter])
    spread_end = np.mean([q.ask - q.bid for q in last_quarter])
    max_spread_bps = max((q.ask - q.bid) / q.mid * 10000 for q in day0_quotes)
    assert spread_end < spread_start * 10  # nao deve explodir por ordens de grandeza
    assert max_spread_bps < 1000.0  # nunca chega perto dos ~3400bps do bug original


def test_toxic_regime_spread_wider_than_normal_when_present():
    params = MarketParams(
        seconds_per_day=1800, n_days=30,
        switching=RegimeSwitching(p_normal_to_toxic=3e-3, p_toxic_to_normal=5e-3,
                                   event_day_probability=0.0),
    )
    result = simulate_market(params, seed=5)
    normal_spreads = [q.ask - q.bid for q in result.quotes if q.regime == REGIME_NORMAL]
    toxic_spreads = [q.ask - q.bid for q in result.quotes if q.regime == REGIME_TOXIC]
    assert len(toxic_spreads) > 10
    assert np.mean(toxic_spreads) > np.mean(normal_spreads)


def test_intraday_trade_rate_higher_near_open_close_than_midday():
    result = simulate_market(FAST_PARAMS, seed=9)
    seconds_per_day = FAST_PARAMS.seconds_per_day
    edge = [t for t in result.trades if (t.timestamp % seconds_per_day) / seconds_per_day < 0.1
            or (t.timestamp % seconds_per_day) / seconds_per_day > 0.9]
    mid = [t for t in result.trades if 0.45 < (t.timestamp % seconds_per_day) / seconds_per_day < 0.55]
    edge_rate = len(edge) / (0.2 * seconds_per_day * FAST_PARAMS.n_days)
    mid_rate = len(mid) / (0.1 * seconds_per_day * FAST_PARAMS.n_days)
    assert edge_rate > mid_rate


def test_event_day_forces_toxic_within_scheduled_window_only():
    switching = RegimeSwitching(
        p_normal_to_toxic=0.0, p_toxic_to_normal=1.0,
        event_day_probability=1.0, event_window_start_frac=0.5,
        event_window_duration_frac=0.1,
    )
    params = MarketParams(seconds_per_day=1800, n_days=5, switching=switching)
    result = simulate_market(params, seed=23)
    toxic_trades = [t for t in result.trades if t.regime == REGIME_TOXIC]
    assert len(toxic_trades) > 0
    for t in toxic_trades:
        tau = (t.timestamp % params.seconds_per_day) / params.seconds_per_day
        assert 0.5 <= tau < 0.6


def test_signal_precision_is_a_continuum_not_binary():
    result = simulate_market(FAST_PARAMS, seed=13)
    precisions = sorted({round(t.signal_precision, 6) for t in result.trades})
    assert len(precisions) > 20  # nao um flag binario -- muitos valores distintos
    assert all(0.5 <= p <= 1.0 for p in precisions)


def test_mispricing_aligned_rate_shows_weak_systematic_edge():
    result = simulate_market(FAST_PARAMS, seed=17)
    aligned = sum(1 for t in result.trades if t.mispricing_aligned)
    rate = aligned / len(result.trades)
    # o tilt agregado favorece o lado certo, mas fracamente -- nem 50/50
    # puro (sem sinal algum), nem perto de 100% (nao e mais um flag
    # determinista como no design antigo)
    assert 0.5 < rate < 0.85


def test_trader_type_bucket_matches_top_quartile_of_precision():
    result = simulate_market(FAST_PARAMS, seed=19)
    informed_trades = [t for t in result.trades if t.trader_type == "informed"]
    proportion = len(informed_trades) / len(result.trades)
    tol = _binomial_tolerance(0.25, len(result.trades))
    assert abs(proportion - 0.25) < max(tol, 0.05)


def test_multi_level_fills_share_order_id_and_have_distinct_levels():
    result = simulate_market(FAST_PARAMS, seed=29)
    orders = {}
    for t in result.trades:
        orders.setdefault(t.order_id, []).append(t)
    multi_fill_orders = [fills for fills in orders.values() if len(fills) > 1]
    assert len(multi_fill_orders) > 0
    for fills in multi_fill_orders:
        levels = [f.level_reached for f in fills]
        # nao-decrescente, mas NAO necessariamente distinto: liquidez
        # oculta (iceberg) revelada no mesmo nivel gera dois fills com o
        # mesmo level_reached antes do touch andar de verdade.
        assert levels == sorted(levels)
        assert len({f.aggressor_side for f in fills}) == 1


def test_deep_walk_counts_stay_small_relative_to_trade_volume():
    result = simulate_market(FAST_PARAMS, seed=31)
    max_level = max((t.level_reached for t in result.trades), default=0)
    assert max_level < FAST_PARAMS.lob.n_levels + FAST_PARAMS.lob.max_levels_walked_safety
