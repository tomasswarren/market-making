"""Configuracao compartilhada pelos scripts de cada fase: caminhos de dados/
figuras e a parametrizacao canonica do mercado sintetico (LOB+Hawkes) e do
motor AS naive, usadas por TODOS os scripts (garante que todas as fases
analisam exatamente o mesmo mercado e partem do mesmo "chute" a priori).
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
# horizonte bem curto (2s), nao os 30s do design antigo: o motor LOB+Hawkes
# tem cadencia de eventos muito mais rapida que o Poisson antigo -- em
# poucos segundos ja aconteceram varios outros eventos que diluem/revertem o
# efeito especifico de um trade (ver tests/test_spread_decomposition.py e a
# Fase 4 do livro para a discussao completa desse achado).
IMPACT_HORIZON_SECONDS = 2.0
QUOTE_SIZE = 100.0
CALIBRATION_MIN_DAYS = 10


def build_market_params() -> MarketParams:
    """Parametrizacao canonica: LOB de 10 niveis + Hawkes 6D calibrados a
    faixas plausiveis (nao ajustados contra dado real de B3 -- decisao
    100% sintetica do projeto), sessao completa de 23.400s (6h30, B3),
    30 dias simulados (equilibrio entre poder estatistico para a comparacao
    de regime/walk-forward e tempo de execucao do motor orientado a
    eventos)."""
    return MarketParams(seconds_per_day=23400, n_days=30)


def build_naive_as_params() -> ASParams:
    """"Chute" a priori, NAO calibrado nos dados -- o ponto de partida
    honesto que a Fase 5 vai comparar contra a versao calibrada. Convencao
    T=1 dia (ver strategy/avellaneda_stoikov.py); sigma = s0*vol-alvo (2%),
    k e A sao ordens de grandeza plausiveis escolhidas sem otimizar contra o
    resultado do backtest."""
    return ASParams(sigma=30.0 * 0.02, gamma=0.005, k=65.0, A=1000.0, T=1.0)


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
