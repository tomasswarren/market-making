"""Configuracao compartilhada pelos scripts de cada fase: caminhos de dados/
figuras e a parametrizacao canonica do mercado sintetico e do motor AS naive,
usadas por TODOS os scripts (garante que todas as fases analisam exatamente o
mesmo mercado e partem do mesmo "chute" a priori).
"""
from __future__ import annotations

from pathlib import Path

from mm_acoes.data.simulator import MarketParams
from mm_acoes.strategy.avellaneda_stoikov import ASParams

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "book" / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "sim_default"

SIMULATION_SEED = 2026
KYLE_WINDOW_SECONDS = 60.0
IMPACT_HORIZON_SECONDS = 30.0
QUOTE_SIZE = 100.0
CALIBRATION_MIN_DAYS = 10


def build_market_params() -> MarketParams:
    """Calibracao a "blue-chip liquido B3": tick 1 centavo, half-spread base
    ~8bps a R$30, vol diaria ~2%, evento tipo Copom ~1x/mes. 40 dias simulados
    dao amostra suficiente para a comparacao de regime (Fase 3) e para a
    validacao walk-forward (Fase 5)."""
    return MarketParams(
        s0=30.0, tick_size=0.01, base_spread_bps=8.0, base_impact_currency=0.02,
        daily_vol=0.02, seconds_per_day=23400, n_days=40, dt=1.0,
    )


def build_naive_as_params() -> ASParams:
    """"Chute" a priori, NAO calibrado nos dados -- o ponto de partida honesto
    que a Fase 5 vai comparar contra a versao calibrada. sigma = s0*daily_vol
    (unico numero que qualquer analista razoavel estimaria de cabeca sem olhar
    o livro de ofertas); k e A sao ordens de grandeza plausiveis, escolhidas
    sem otimizar contra o resultado do backtest."""
    return ASParams(sigma=30.0 * 0.02, gamma=0.005, k=65.0, A=1000.0, T=1.0)


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
