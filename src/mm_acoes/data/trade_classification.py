"""Classificacao do lado agressor de trades pelo algoritmo de Lee & Ready (1991).

Passo 1 do projeto: como o simulador guarda o `aggressor_side` verdadeiro em cada
`SimulatedTrade`, este e o unico lugar (real ou sintetico) onde da para medir a
taxa de erro do Lee-Ready contra uma verdade conhecida, em vez de apenas assumir
que o algoritmo funciona.
"""
from __future__ import annotations

import bisect
from typing import Dict, List, Optional, Sequence

from mm_acoes.data.simulator import Quote, SimulatedTrade, Side


def prevailing_quote_at(quotes: Sequence[Quote], timestamp: float, lag_seconds: float = 0.0) -> Quote:
    """Retorna a ultima quote estritamente anterior a `timestamp - lag_seconds`.

    Convencao Lee & Ready (1991): usar a quote vigente ANTES do trade, com um
    pequeno lag para evitar contaminacao por relatorios simultaneos de trade e
    quote. Como o simulador deste projeto e sincrono e nao tem esse artefato de
    relato, `lag_seconds=0.0` e o default -- o parametro fica exposto para a
    Fase 2 do livro discutir a sensibilidade do resultado a essa escolha.
    """
    quote_timestamps = [q.timestamp for q in quotes]
    idx = _prevailing_index(quote_timestamps, timestamp, lag_seconds)
    if idx < 0:
        raise ValueError("nenhuma quote anterior ao timestamp informado")
    return quotes[idx]


def _prevailing_index(quote_timestamps: Sequence[float], timestamp: float, lag_seconds: float) -> int:
    target = timestamp - lag_seconds
    return bisect.bisect_right(quote_timestamps, target) - 1


def classify_lee_ready(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                        lag_seconds: float = 0.0) -> List[Side]:
    """Classifica o lado agressor de cada trade pelo algoritmo de Lee & Ready.

    1. Quote rule: preco do trade > mid vigente -> "buy"; < mid -> "sell".
    2. Tick test (desempate quando preco do trade == mid vigente): preco subiu
       em relacao ao trade anterior -> "buy"; desceu -> "sell"; preco igual ao
       trade anterior (zero-tick) -> propaga o rotulo do trade anterior.
    """
    quote_timestamps = [q.timestamp for q in quotes]
    labels: List[Side] = []
    last_label: Optional[Side] = None
    last_price: Optional[float] = None

    for trade in trades:
        idx = _prevailing_index(quote_timestamps, trade.timestamp, lag_seconds)
        mid = quotes[idx].mid if idx >= 0 else trade.mid_before

        if trade.price > mid:
            label: Side = "buy"
        elif trade.price < mid:
            label = "sell"
        elif last_price is None:
            label = "buy"
        elif trade.price > last_price:
            label = "buy"
        elif trade.price < last_price:
            label = "sell"
        else:
            label = last_label if last_label is not None else "buy"

        labels.append(label)
        last_label = label
        last_price = trade.price

    return labels


def misclassification_rate(predicted: Sequence[Side], ground_truth: Sequence[Side]) -> float:
    n = len(predicted)
    errors = sum(1 for p, g in zip(predicted, ground_truth) if p != g)
    return errors / n


def confusion_matrix(predicted: Sequence[Side], ground_truth: Sequence[Side]) -> Dict[Side, Dict[Side, int]]:
    """matrix[verdade][previsto] = contagem."""
    matrix: Dict[Side, Dict[Side, int]] = {"buy": {"buy": 0, "sell": 0}, "sell": {"buy": 0, "sell": 0}}
    for p, g in zip(predicted, ground_truth):
        matrix[g][p] += 1
    return matrix


def misclassification_by_group(predicted: Sequence[Side], ground_truth: Sequence[Side],
                                group_labels: Sequence[str]) -> Dict[str, float]:
    groups: Dict[str, List[int]] = {}
    for i, g in enumerate(group_labels):
        groups.setdefault(g, []).append(i)
    return {
        g: misclassification_rate([predicted[i] for i in idxs], [ground_truth[i] for i in idxs])
        for g, idxs in groups.items()
    }
