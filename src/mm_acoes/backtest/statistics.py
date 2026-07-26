"""Metricas ajustadas a risco de uma serie de P&L diario -- P&L bruto sozinho
nao diz se uma estrategia e boa: duas estrategias com o mesmo lucro total
podem ter volatilidade, risco de cauda (downside) e profundidade de perdas
(drawdown) completamente diferentes. So numpy/scipy, sem dependencias novas
(mesmo padrao do modulo de estatisticas do projeto-irmao `mm_options`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def sharpe_ratio(daily_pnl: np.ndarray, annualization_factor: float = 252.0,
                  risk_free: float = 0.0) -> float:
    """Retorno medio em excesso do risk-free, por unidade de desvio padrao,
    anualizado por raiz(annualization_factor) -- a metrica classica de
    retorno ajustado a risco (Sharpe 1966). Penaliza volatilidade em
    QUALQUER direcao, para cima ou para baixo -- ver `sortino_ratio` para
    uma versao que penaliza so o downside."""
    excess = np.asarray(daily_pnl, dtype=float) - risk_free
    std = np.std(excess, ddof=1)
    if std <= 1e-12:
        return 0.0
    return float(np.mean(excess) / std * math.sqrt(annualization_factor))


def sortino_ratio(daily_pnl: np.ndarray, target: float = 0.0,
                   annualization_factor: float = 252.0) -> float:
    """Como o Sharpe, mas o denominador (desvio downside) so conta
    observacoes ABAIXO do alvo -- nao penaliza volatilidade positiva (dias
    muito bons), so o risco de perda de verdade. Retorna +inf se nao houve
    NENHUM dia abaixo do alvo e o retorno medio e positivo (risco de perda
    zero observado); 0.0 se o retorno medio e <= 0 nesse caso."""
    pnl = np.asarray(daily_pnl, dtype=float)
    excess = pnl - target
    downside = pnl[pnl < target] - target
    downside_dev = math.sqrt(np.mean(downside ** 2)) if len(downside) > 0 else 0.0
    mean_excess = float(np.mean(excess))
    if downside_dev <= 1e-12:
        return float("inf") if mean_excess > 0 else 0.0
    return mean_excess / downside_dev * math.sqrt(annualization_factor)


def max_drawdown(daily_pnl: np.ndarray) -> float:
    """Maior queda pico-a-vale da curva de P&L ACUMULADO, em unidades de
    P&L (nao percentual -- este projeto trabalha com P&L em moeda, nao
    retorno sobre capital). Sempre >= 0; 0 significa que o P&L acumulado
    nunca caiu abaixo de um maximo anterior."""
    cumulative = np.cumsum(np.asarray(daily_pnl, dtype=float))
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    return float(np.max(drawdown)) if len(drawdown) > 0 else 0.0


def calmar_ratio(daily_pnl: np.ndarray, annualization_factor: float = 252.0) -> float:
    """Retorno anualizado dividido pelo maior drawdown -- quanto retorno a
    estrategia entrega por unidade da PIOR perda acumulada que ela chegou a
    infligir, nao da volatilidade media (diferenca de enfase frente a
    Sharpe/Sortino: aqui o que importa e o pior cenario realizado, nao a
    dispersao tipica)."""
    mdd = max_drawdown(daily_pnl)
    annualized_return = float(np.mean(daily_pnl)) * annualization_factor
    if mdd <= 1e-12:
        return float("inf") if annualized_return > 0 else 0.0
    return annualized_return / mdd


@dataclass(frozen=True)
class RiskAdjustedSummary:
    total_pnl: float
    mean_daily_pnl: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float


def summarize(daily_pnl: np.ndarray, annualization_factor: float = 252.0) -> RiskAdjustedSummary:
    pnl = np.asarray(daily_pnl, dtype=float)
    return RiskAdjustedSummary(
        total_pnl=float(np.sum(pnl)),
        mean_daily_pnl=float(np.mean(pnl)),
        sharpe=sharpe_ratio(pnl, annualization_factor),
        sortino=sortino_ratio(pnl, annualization_factor=annualization_factor),
        max_drawdown=max_drawdown(pnl),
        calmar=calmar_ratio(pnl, annualization_factor),
    )
