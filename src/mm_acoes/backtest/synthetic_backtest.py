"""Backtest orientado a eventos do motor Avellaneda-Stoikov/GLFT sobre um
mercado simulado -- Passo 4 do projeto: mede o P&L de um dealer que cota
`as_quotes` a cada atualizacao de mercado e preenche quando um trade do
simulador "bate" a cotacao do dealer.

Simplificacao de realismo, documentada e nao escondida (mesmo espirito do
`execution_simulator.py` do projeto-irmao de opcoes): o preenchimento e
deterministico ao tocar o preco (sem fila/prioridade de tempo dentro do mesmo
nivel de preco) -- se o trade do simulador executa a um preco que cruza a
cotacao do dealer, o dealer e preenchido integralmente ate `quote_size`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from mm_acoes.data.simulator import SimulationResult
from mm_acoes.strategy.avellaneda_stoikov import ASParams, as_quotes


@dataclass
class BacktestResult:
    transaction_pnl: float   # caixa realizado de todas as execucoes do dealer
    inventory_pnl: float     # mark-to-market do inventario residual no fim do backtest
    inventory_history: List[Tuple[float, float]]
    quote_history: List[Tuple[float, float, float]]  # (timestamp, bid, ask)

    @property
    def total_pnl(self) -> float:
        return self.transaction_pnl + self.inventory_pnl


def run_as_backtest(simulation: SimulationResult, params: ASParams, quote_size: float = 100.0) -> BacktestResult:
    """Roda o motor AS/GLFT sobre a rodada simulada.

    `t` na formula AS e a fracao do dia decorrida (tau), reiniciando a cada dia
    -- o inventario, porem, NAO e resetado entre dias (so e marcado a mercado
    uma unica vez, no fim de todo o backtest, em `inventory_pnl`); isso e uma
    simplificacao deliberada (o termo T-t da formula reflete o horizonte
    intradiario mesmo que o inventario persista de um dia para o outro).
    """
    seconds_per_day = simulation.params.seconds_per_day
    inventory = 0.0
    transaction_pnl = 0.0
    inventory_history: List[Tuple[float, float]] = []
    quote_history: List[Tuple[float, float, float]] = []

    # kind_priority garante que, no mesmo timestamp, um trade seja processado
    # ANTES da atualizacao de quote que o mesmo trade eventualmente causou
    # (trade informado move o mid e uma nova quote e registrada no mesmo
    # instante) -- sem isso, o trade seria injustamente comparado contra a
    # cotacao POS-trade, que ele mesmo produziu.
    events = sorted(
        [(q.timestamp, 1, "quote", q) for q in simulation.quotes]
        + [(t.timestamp, 0, "trade", t) for t in simulation.trades],
        key=lambda e: (e[0], e[1]),
    )

    current_bid = None
    current_ask = None
    last_mid = simulation.params.s0

    for ts, _, kind, obj in events:
        day = obj.day
        tau = (ts - day * seconds_per_day) / seconds_per_day
        tau = min(max(tau, 0.0), 1.0)

        if kind == "quote":
            last_mid = obj.mid
            current_bid, current_ask = as_quotes(last_mid, inventory, params, t=tau)
            quote_history.append((ts, current_bid, current_ask))
        else:
            trade = obj
            if current_bid is None:
                continue
            if trade.aggressor_side == "buy" and trade.price >= current_ask:
                fill = min(quote_size, trade.size)
                inventory -= fill
                transaction_pnl += fill * current_ask
            elif trade.aggressor_side == "sell" and trade.price <= current_bid:
                fill = min(quote_size, trade.size)
                inventory += fill
                transaction_pnl -= fill * current_bid
        inventory_history.append((ts, inventory))

    inventory_pnl = inventory * last_mid
    return BacktestResult(
        transaction_pnl=transaction_pnl, inventory_pnl=inventory_pnl,
        inventory_history=inventory_history, quote_history=quote_history,
    )
