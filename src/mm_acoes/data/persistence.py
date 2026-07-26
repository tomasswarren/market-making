"""Persistencia de rodadas de simulacao (parquet + sidecar JSON dos parametros).

Cada script de fase le a MESMA rodada persistida em vez de re-simular, garantindo
que todas as fases (Lee-Ready, Kyle's lambda, decomposicao de spread, backtest)
analisam exatamente o mesmo mercado sintetico -- mesmo padrao do
`data/raw/deribit_sample` -> `loader.py` do projeto-irmao (mm_options).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from mm_acoes.data.simulator import (
    MarketParams,
    Quote,
    RegimeParams,
    RegimeSwitching,
    SimulatedTrade,
    SimulationResult,
    default_intraday_u_shape,
)

TRADES_FILE = "trades.parquet"
QUOTES_FILE = "quotes.parquet"
FUNDAMENTAL_FILE = "fundamental.parquet"
PARAMS_FILE = "params.json"


def _params_to_dict(params: MarketParams) -> Dict[str, Any]:
    d = asdict(params)
    d.pop("intraday_vol_curve", None)  # funcao nao serializavel -- ver load_simulation
    return d


def _params_from_dict(d: Dict[str, Any]) -> MarketParams:
    regimes = {name: RegimeParams(**rp) for name, rp in d["regimes"].items()}
    switching = RegimeSwitching(**d["switching"])
    return MarketParams(
        s0=d["s0"], tick_size=d["tick_size"], base_spread_bps=d["base_spread_bps"],
        base_impact_currency=d["base_impact_currency"], daily_vol=d["daily_vol"],
        seconds_per_day=d["seconds_per_day"], n_days=d["n_days"], dt=d["dt"],
        jump_rate_per_day=d["jump_rate_per_day"], jump_vol=d["jump_vol"],
        trade_size=d["trade_size"], intraday_vol_curve=default_intraday_u_shape,
        regimes=regimes, switching=switching,
    )


def save_simulation(result: SimulationResult, path: Path) -> None:
    """Salva trades/quotes/fundamental em parquet e os parametros em JSON.

    `intraday_vol_curve` nao e persistido (funcao Python nao serializavel em
    JSON/parquet) -- `load_simulation` sempre reconstroi com
    `default_intraday_u_shape`, o que e adequado porque nenhum script deste
    projeto usa uma curva customizada.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    trades_df = pd.DataFrame([asdict(t) for t in result.trades])
    quotes_df = pd.DataFrame([asdict(q) for q in result.quotes])
    fundamental_df = pd.DataFrame(result.fundamental, columns=["timestamp", "day", "fundamental"])

    trades_df.to_parquet(path / TRADES_FILE, index=False)
    quotes_df.to_parquet(path / QUOTES_FILE, index=False)
    fundamental_df.to_parquet(path / FUNDAMENTAL_FILE, index=False)

    with open(path / PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(_params_to_dict(result.params), f, indent=2)


def load_simulation(path: Path) -> SimulationResult:
    """Reconstroi um SimulationResult a partir do que foi salvo por save_simulation."""
    path = Path(path)
    trades_df = pd.read_parquet(path / TRADES_FILE)
    quotes_df = pd.read_parquet(path / QUOTES_FILE)
    fundamental_df = pd.read_parquet(path / FUNDAMENTAL_FILE)

    with open(path / PARAMS_FILE, "r", encoding="utf-8") as f:
        params = _params_from_dict(json.load(f))

    trades = [SimulatedTrade(**row) for row in trades_df.to_dict(orient="records")]
    quotes = [Quote(**row) for row in quotes_df.to_dict(orient="records")]
    fundamental = [tuple(row) for row in fundamental_df.itertuples(index=False, name=None)]

    return SimulationResult(trades=trades, quotes=quotes, fundamental=fundamental, params=params)
