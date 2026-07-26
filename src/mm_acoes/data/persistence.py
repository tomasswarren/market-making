"""Persistencia de rodadas de simulacao (parquet + sidecar JSON dos parametros).

Cada script de fase le a MESMA rodada persistida em vez de re-simular, garantindo
que todas as fases (Lee-Ready, Kyle's lambda, decomposicao de spread, backtest)
analisam exatamente o mesmo mercado sintetico -- mesmo padrao do
`data/raw/deribit_sample` -> `loader.py` do projeto-irmao (mm_options).

Adaptado para o design LOB+Hawkes: `MarketParams` agora tem sub-objetos
aninhados (`LOBConfig`, `HawkesParams` com arrays numpy, `BaselineRates`,
`RegimeShockParams` com `SignalPrecisionDistribution` aninhada) -- cada um
serializado explicitamente em vez de um `dataclasses.asdict()` generico
(que nao sabe converter arrays numpy para JSON).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from mm_acoes.data.hawkes import HawkesParams
from mm_acoes.data.lob import LOBConfig
from mm_acoes.data.regimes import RegimeShockParams, RegimeSwitching
from mm_acoes.data.signals import SignalPrecisionDistribution
from mm_acoes.data.simulator import (
    BaselineRates,
    DepthSnapshot,
    MarketParams,
    Quote,
    SimulatedTrade,
    SimulationResult,
    default_intraday_u_shape,
)

TRADES_FILE = "trades.parquet"
QUOTES_FILE = "quotes.parquet"
FUNDAMENTAL_FILE = "fundamental.parquet"
DEPTH_FILE = "depth_snapshots.parquet"
PARAMS_FILE = "params.json"


def _hawkes_params_to_dict(hawkes: HawkesParams) -> Dict[str, Any]:
    return {"alpha": hawkes.alpha.tolist(), "beta": hawkes.beta.tolist()}


def _hawkes_params_from_dict(d: Dict[str, Any]) -> HawkesParams:
    return HawkesParams(alpha=np.array(d["alpha"]), beta=np.array(d["beta"]))


def _regime_shock_to_dict(shock: RegimeShockParams) -> Dict[str, Any]:
    return asdict(shock)  # precision_distribution e dataclass de floats -- asdict recursa sem problema


def _regime_shock_from_dict(d: Dict[str, Any]) -> RegimeShockParams:
    d = dict(d)
    d["precision_distribution"] = SignalPrecisionDistribution(**d["precision_distribution"])
    return RegimeShockParams(**d)


def _params_to_dict(params: MarketParams) -> Dict[str, Any]:
    return {
        "s0": params.s0, "tick_size": params.tick_size, "daily_vol": params.daily_vol,
        "seconds_per_day": params.seconds_per_day, "n_days": params.n_days,
        "jump_rate_per_day": params.jump_rate_per_day, "jump_vol": params.jump_vol,
        "base_order_size": params.base_order_size, "size_precision_kappa": params.size_precision_kappa,
        "lob": asdict(params.lob),
        "hawkes": _hawkes_params_to_dict(params.hawkes),
        "base_rates": asdict(params.base_rates),
        "regimes": {name: _regime_shock_to_dict(rs) for name, rs in params.regimes.items()},
        "switching": asdict(params.switching),
    }


def _params_from_dict(d: Dict[str, Any]) -> MarketParams:
    return MarketParams(
        s0=d["s0"], tick_size=d["tick_size"], daily_vol=d["daily_vol"],
        seconds_per_day=d["seconds_per_day"], n_days=d["n_days"],
        jump_rate_per_day=d["jump_rate_per_day"], jump_vol=d["jump_vol"],
        base_order_size=d["base_order_size"], size_precision_kappa=d["size_precision_kappa"],
        intraday_vol_curve=default_intraday_u_shape,
        lob=LOBConfig(**d["lob"]),
        hawkes=_hawkes_params_from_dict(d["hawkes"]),
        base_rates=BaselineRates(**d["base_rates"]),
        regimes={name: _regime_shock_from_dict(rs) for name, rs in d["regimes"].items()},
        switching=RegimeSwitching(**d["switching"]),
    )


def save_simulation(result: SimulationResult, path: Path) -> None:
    """Salva trades/quotes/fundamental/depth_snapshots em parquet e os
    parametros em JSON.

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

    if result.depth_snapshots:
        depth_df = pd.DataFrame([
            {"timestamp": snap.timestamp, "day": snap.day,
             "bid_volumes": snap.bid_volumes.tolist(), "ask_volumes": snap.ask_volumes.tolist()}
            for snap in result.depth_snapshots
        ])
        depth_df.to_parquet(path / DEPTH_FILE, index=False)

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

    depth_snapshots = []
    depth_path = path / DEPTH_FILE
    if depth_path.exists():
        depth_df = pd.read_parquet(depth_path)
        for row in depth_df.to_dict(orient="records"):
            depth_snapshots.append(DepthSnapshot(
                timestamp=row["timestamp"], day=row["day"],
                bid_volumes=np.array(row["bid_volumes"]), ask_volumes=np.array(row["ask_volumes"]),
            ))

    return SimulationResult(trades=trades, quotes=quotes, fundamental=fundamental,
                             params=params, depth_snapshots=depth_snapshots)
