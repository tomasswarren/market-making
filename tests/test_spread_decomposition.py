from __future__ import annotations

import numpy as np
import pytest

from mm_acoes.data.simulator import MarketParams, Quote, SimulatedTrade, simulate_market
from mm_acoes.pricing.spread_decomposition import (
    decompose_by_group,
    decompose_spread,
    effective_spread,
    mid_at,
    price_impact,
    realized_spread,
)


def _quote(ts, mid, regime="normal"):
    return Quote(timestamp=ts, publish_timestamp=ts, day=0, bid=mid - 0.05, ask=mid + 0.05, mid=mid, regime=regime)


def _trade(ts, price, side, mid_before, trader_type="noise"):
    return SimulatedTrade(
        timestamp=ts, day=0, price=price, size=100.0, aggressor_side=side,
        trader_type=trader_type, regime="normal", mid_before=mid_before, mid_after=mid_before,
        fundamental_at_trade=mid_before, signal_precision=0.5, mispricing_aligned=False,
        order_id=0, level_reached=0,
    )


def test_mid_at_returns_last_quote_before_or_at_timestamp():
    quotes = [_quote(0, 10.0), _quote(10, 10.2)]
    assert mid_at(quotes, 5) == 10.0
    assert mid_at(quotes, 10) == 10.2
    assert mid_at(quotes, 100) == 10.2


def test_effective_spread_hand_built_no_mid_movement():
    quotes = [_quote(0, 10.0)]
    trades = [_trade(1, 10.05, "buy", mid_before=10.0)]
    eff = effective_spread(trades, quotes)
    assert eff[0] == pytest.approx(0.10)


def test_realized_and_impact_when_mid_does_not_move():
    quotes = [_quote(0, 10.0), _quote(60, 10.0)]
    trades = [_trade(1, 10.05, "buy", mid_before=10.0)]
    eff = effective_spread(trades, quotes)[0]
    real = realized_spread(trades, quotes, horizon_seconds=30)[0]
    impact = price_impact(trades, quotes, horizon_seconds=30)[0]
    assert abs(eff - 0.10) < 1e-9
    assert abs(real - 0.10) < 1e-9
    assert abs(impact - 0.0) < 1e-9


def test_realized_and_impact_when_mid_moves_up_after_buy():
    quotes = [_quote(0, 10.0), _quote(30, 10.10)]
    trades = [_trade(1, 10.05, "buy", mid_before=10.0)]
    eff = effective_spread(trades, quotes)[0]
    real = realized_spread(trades, quotes, horizon_seconds=30)[0]
    impact = price_impact(trades, quotes, horizon_seconds=30)[0]
    assert abs(eff - 0.10) < 1e-9
    assert abs(real - (-0.10)) < 1e-9  # dealer perdeu: vendeu a 10.05, mid subiu p/ 10.10
    assert abs(impact - 0.20) < 1e-9


def test_accounting_identity_effective_equals_realized_plus_impact():
    params = MarketParams(seconds_per_day=3600, n_days=5)
    result = simulate_market(params, seed=31)
    eff = effective_spread(result.trades, result.quotes)
    real = realized_spread(result.trades, result.quotes, horizon_seconds=30)
    impact = price_impact(result.trades, result.quotes, horizon_seconds=30)
    np.testing.assert_allclose(eff, real + impact, atol=1e-9)


def test_noise_only_trades_have_near_zero_mean_price_impact():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=32)
    noise_trades = [t for t in result.trades if t.trader_type == "noise"]
    impact = price_impact(noise_trades, result.quotes, horizon_seconds=30)
    assert abs(np.mean(impact)) < 0.01


def test_informed_trades_have_larger_average_order_size_than_noise():
    # NAO comparamos price_impact(informado) vs price_impact(ruido) aqui: em
    # qualquer horizonte testado (1-30s) essa diferenca e da ordem do ruido
    # de amostragem e troca de sinal entre seeds -- o motor LOB+Hawkes tem
    # cadencia de eventos rapida o bastante para que o impacto especifico de
    # um trade se dilua/reverta antes de qualquer horizonte fixo capturar um
    # sinal robusto por bucket informado/ruido. O canal causal robusto e
    # tamanho de ordem -> profundidade de book consumida (validado de forma
    # muito mais confiavel, agregando centenas de ordens, em
    # diagnostics/stylized_facts.py::test_impact_vs_size_is_concave). Aqui
    # testamos so o elo inicial da cadeia causal (precisao -> tamanho), que e
    # robusto entre seeds por construcao de `draw_order_size`.
    params = MarketParams(seconds_per_day=3600, n_days=20)
    result = simulate_market(params, seed=32)
    informed = [t for t in result.trades if t.trader_type == "informed"]
    noise = [t for t in result.trades if t.trader_type == "noise"]
    assert np.mean([t.size for t in informed]) > np.mean([t.size for t in noise])


def test_decompose_by_group_returns_one_entry_per_group():
    params = MarketParams(seconds_per_day=3600, n_days=10)
    result = simulate_market(params, seed=32)
    labels = [t.trader_type for t in result.trades]
    decomposed = decompose_by_group(result.trades, result.quotes, horizon_seconds=30, group_labels=labels)
    assert set(decomposed.keys()) == {"informed", "noise"}
    assert decomposed["informed"].n_trades + decomposed["noise"].n_trades == len(result.trades)
