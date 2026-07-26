from __future__ import annotations

import pytest

from mm_acoes.strategy.avellaneda_stoikov import ASParams, as_quotes, optimal_half_spread, reservation_price

# Convencao (igual ao exemplo numerico classico de Avellaneda & Stoikov 2008):
# T representa UM dia de negociacao como unidade de tempo (T=1.0), t em [0,1] e a
# fracao do dia decorrida, e sigma e a volatilidade DIARIA (nao por segundo) do
# mid, em unidades de preco -- ver strategy/calibration.py para a conversao a
# partir do sigma por segundo do simulador.
BASE = ASParams(sigma=0.6, gamma=0.1, k=1.5, A=140.0, T=1.0)


def test_reservation_price_below_mid_when_long_inventory():
    r = reservation_price(mid=30.0, q=5, params=BASE, t=0.0)
    assert r < 30.0


def test_reservation_price_above_mid_when_short_inventory():
    r = reservation_price(mid=30.0, q=-5, params=BASE, t=0.0)
    assert r > 30.0


def test_reservation_price_equals_mid_when_flat():
    r = reservation_price(mid=30.0, q=0, params=BASE, t=0.0)
    assert r == pytest.approx(30.0)


def test_half_spread_increases_with_gamma():
    # a partir de gamma ~ 0.3 o termo de inventario passa a dominar o termo de
    # liquidez e a funcao fica monotonica crescente (ha um minimo local perto
    # de gamma ~ 0.27 para estes sigma/k -- por isso o teste comeca acima dele).
    gammas = [0.35, 0.6, 1.0, 1.5, 2.0]
    spreads = [optimal_half_spread(ASParams(sigma=0.6, gamma=g, k=1.5, A=140.0, T=1.0), t=0.0) for g in gammas]
    assert spreads == sorted(spreads)
    assert spreads[0] < spreads[-1]


def test_half_spread_increases_with_sigma():
    sigmas = [0.1, 0.3, 0.6, 1.0, 2.0]
    spreads = [optimal_half_spread(ASParams(sigma=s, gamma=0.1, k=1.5, A=140.0, T=1.0), t=0.0) for s in sigmas]
    assert spreads == sorted(spreads)
    assert spreads[0] < spreads[-1]


def test_half_spread_increases_with_time_to_go():
    ts = [0.99, 0.8, 0.6, 0.4, 0.2, 0.0]  # ordem de t decrescente -> (T-t) crescente
    spreads = [optimal_half_spread(BASE, t=t) for t in ts]
    assert spreads == sorted(spreads)
    assert spreads[0] < spreads[-1]


def test_gamma_near_zero_collapses_to_liquidity_only_spread():
    p = ASParams(sigma=0.6, gamma=1e-6, k=1.5, A=140.0, T=1.0)
    half = optimal_half_spread(p, t=0.0)
    assert half == pytest.approx(1.0 / 1.5, rel=1e-4)


def test_as_quotes_symmetric_around_reservation_price_when_flat():
    bid, ask = as_quotes(mid=30.0, q=0, params=BASE, t=0.0)
    r = reservation_price(30.0, 0, BASE, t=0.0)
    assert ask - r == pytest.approx(r - bid)
    assert bid < 30.0 < ask


def test_as_quotes_bid_below_ask():
    bid, ask = as_quotes(mid=30.0, q=3, params=BASE, t=0.5)
    assert bid < ask
