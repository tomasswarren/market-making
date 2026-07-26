from __future__ import annotations

import numpy as np
import pytest

from mm_acoes.data.lob import LOBConfig, LimitOrderBook

CONFIG = LOBConfig(n_levels=5, tick_size=0.01, base_level_volume=100.0, level_decay=0.8)


def _book(seed=0) -> LimitOrderBook:
    return LimitOrderBook(CONFIG, mid0=10.0, rng=np.random.default_rng(seed))


def test_best_bid_below_best_ask_initially():
    book = _book()
    assert book.best_bid() < book.best_ask()


def test_prices_are_tick_aligned():
    book = _book()
    tick = CONFIG.tick_size
    for p in (book.best_bid(), book.best_ask()):
        ratio = p / tick
        assert abs(ratio - round(ratio)) < 1e-6


def test_market_order_conserves_volume():
    book = _book()
    depth = book.queue_volume("ask", 0)
    fills = book.market_order("buy", depth / 2)
    assert sum(f.volume for f in fills) == pytest.approx(depth / 2)


def test_market_order_exhausting_level_moves_touch():
    book = _book()
    original_ask = book.best_ask()
    depth0 = book.queue_volume("ask", 0)
    book.market_order("buy", depth0)
    assert book.best_ask() == pytest.approx(original_ask + CONFIG.tick_size)
    assert book.deep_walk_count == 0


def test_impact_grows_with_order_size():
    small = _book()
    large = _book()
    mid0 = small.mid()

    small.market_order("buy", 50.0)
    large.market_order("buy", 500.0)

    impact_small = small.mid() - mid0
    impact_large = large.mid() - mid0
    assert impact_large > impact_small
    assert impact_small >= 0
    assert impact_large > 0


def test_cancel_full_touch_widens_spread():
    book = _book()
    spread_before = book.spread()
    vol0 = book.queue_volume("bid", 0)
    book.cancel("bid", 0, vol0)
    assert book.spread() == pytest.approx(spread_before + CONFIG.tick_size)


def test_cancel_partial_does_not_move_touch():
    book = _book()
    ask_before = book.best_ask()
    vol0 = book.queue_volume("ask", 0)
    book.cancel("ask", 0, vol0 / 2)
    assert book.best_ask() == pytest.approx(ask_before)
    assert book.queue_volume("ask", 0) == pytest.approx(vol0 / 2)


def test_improve_tightens_spread_by_one_tick():
    book = _book()
    spread_before = book.spread()
    book.improve("bid", 25.0)
    assert book.spread() == pytest.approx(spread_before - CONFIG.tick_size)
    assert book.queue_volume("bid", 0) == pytest.approx(25.0)


def test_improve_falls_back_to_join_when_spread_at_minimum():
    book = _book()
    # aperta ate o spread minimo (1 tick)
    while book.spread() > CONFIG.tick_size + 1e-9:
        book.improve("bid", 10.0)
    spread_before = book.spread()
    vol_before = book.queue_volume("bid", 0)
    book.improve("bid", 30.0)
    assert book.spread() == pytest.approx(spread_before)
    assert book.queue_volume("bid", 0) == pytest.approx(vol_before + 30.0)


def test_volumes_never_negative_under_random_operations():
    book = _book(seed=7)
    rng = np.random.default_rng(42)
    for _ in range(500):
        action = rng.choice(["market", "cancel", "limit"])
        side_book = rng.choice(["bid", "ask"])
        level = int(rng.integers(0, CONFIG.n_levels))
        vol = float(rng.uniform(1, 50))
        if action == "market":
            book.market_order("buy" if side_book == "ask" else "sell", vol)
        elif action == "cancel":
            book.cancel(side_book, level, vol)
        else:
            book.add_limit_order(side_book, level, vol)

        bid_vols, ask_vols = book.snapshot()
        assert np.all(bid_vols >= 0)
        assert np.all(ask_vols >= 0)
        assert book.best_bid() < book.best_ask()


def test_deep_walk_flagged_when_order_exceeds_tracked_depth():
    book = _book()
    total_ask_depth = book.total_depth("ask")
    huge_order = total_ask_depth * 1000
    fills = book.market_order("buy", huge_order)
    assert book.deep_walk_count > 0
    assert sum(f.volume for f in fills) < huge_order


ICEBERG_CONFIG = LOBConfig(n_levels=5, tick_size=0.01, base_level_volume=100.0,
                            level_decay=0.8, iceberg_probability=1.0,
                            iceberg_visible_fraction_range=(0.2, 0.2))
NO_ICEBERG_CONFIG = LOBConfig(n_levels=5, tick_size=0.01, base_level_volume=100.0,
                               level_decay=0.8, iceberg_probability=0.0)


def test_iceberg_order_splits_visible_and_hidden():
    book = LimitOrderBook(ICEBERG_CONFIG, mid0=10.0, rng=np.random.default_rng(1))
    book.add_limit_order("bid", 1, 100.0)
    visible = book.queue_volume("bid", 1) - ICEBERG_CONFIG.steady_state_depth(1)
    hidden = book.hidden_volume("bid", 1)
    assert visible == pytest.approx(20.0)  # 100 * 0.2
    assert hidden == pytest.approx(80.0)
    assert visible + hidden == pytest.approx(100.0)


def test_no_iceberg_when_probability_zero():
    book = LimitOrderBook(NO_ICEBERG_CONFIG, mid0=10.0, rng=np.random.default_rng(1))
    book.add_limit_order("bid", 1, 100.0)
    assert book.hidden_volume("bid", 1) == 0.0


def test_hidden_reserve_revealed_when_visible_exhausted_touch_does_not_move():
    book = LimitOrderBook(ICEBERG_CONFIG, mid0=10.0, rng=np.random.default_rng(2))
    ask_before = book.best_ask()
    book.add_limit_order("ask", 0, 100.0)  # soma ao seed inicial: visible+=20, hidden+=80
    visible_before = book.queue_volume("ask", 0)
    hidden_before = book.hidden_volume("ask", 0)
    assert hidden_before == pytest.approx(80.0)

    fills = book.market_order("buy", visible_before + 30.0)  # consome todo o visivel + parte do oculto
    assert book.best_ask() == pytest.approx(ask_before)  # touch nao andou -- oculto cobriu o resto
    assert sum(f.volume for f in fills) == pytest.approx(visible_before + 30.0)
    # a reserva oculta e revelada de UMA VEZ ao esgotar o visivel (nao aos
    # poucos): o que sobrou dela agora esta VISIVEL, nao mais oculto.
    assert book.hidden_volume("ask", 0) == pytest.approx(0.0)
    assert book.queue_volume("ask", 0) == pytest.approx(hidden_before - 30.0)


def test_market_order_conserves_volume_with_iceberg_present():
    book = LimitOrderBook(ICEBERG_CONFIG, mid0=10.0, rng=np.random.default_rng(3))
    book.add_limit_order("ask", 0, 200.0)
    total_available = book.queue_volume("ask", 0) + book.hidden_volume("ask", 0)
    take = total_available / 2
    fills = book.market_order("buy", take)
    assert sum(f.volume for f in fills) == pytest.approx(take)
