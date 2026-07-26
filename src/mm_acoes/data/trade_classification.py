"""Classificacao do lado agressor de trades pelo algoritmo de Lee & Ready (1991).

Passo 1 do projeto: como o simulador guarda o `aggressor_side` verdadeiro em cada
`SimulatedTrade`, este e o unico lugar (real ou sintetico) onde da para medir a
taxa de erro do Lee-Ready contra uma verdade conhecida, em vez de apenas assumir
que o algoritmo funciona.

Usa `Quote.publish_timestamp` (nao `Quote.timestamp`) para decidir qual quote
estava "vigente" no momento do trade -- ou seja, simula o que um observador em
tempo real realmente enxergava, nao o estado verdadeiro (e instantaneo) do
book. Essa e a fonte real de erro do algoritmo aqui: a defasagem de
disseminacao entre o book mudar e essa mudanca ficar publicamente visivel.
"""
from __future__ import annotations

import bisect
from typing import Dict, List, Optional, Sequence, Tuple

from mm_acoes.data.simulator import Quote, SimulatedTrade, Side


def _sorted_by_publish(quotes: Sequence[Quote]) -> Tuple[List[Quote], List[float]]:
    """Quotes ordenadas por `publish_timestamp` -- pode diferir da ordem por
    `timestamp` (a ordem em que o book realmente mudou), porque a latencia de
    disseminacao e sorteada por quote, entao quotes mais recentes podem ficar
    visiveis antes de quotes mais antigas com latencia maior."""
    order = sorted(range(len(quotes)), key=lambda i: quotes[i].publish_timestamp)
    sorted_quotes = [quotes[i] for i in order]
    return sorted_quotes, [q.publish_timestamp for q in sorted_quotes]


def prevailing_quote_at(quotes: Sequence[Quote], timestamp: float, lag_seconds: float = 0.0) -> Quote:
    """Retorna a ultima quote cuja `publish_timestamp` e estritamente anterior
    a `timestamp - lag_seconds` -- ou seja, a quote que um observador em
    tempo real realmente tinha disponivel naquele instante.

    `lag_seconds` e uma defasagem ADICIONAL (alem da latencia de disseminacao
    ja embutida no simulador) -- usado na Fase 2 do livro para testar
    cenarios de latencia pior que a modelada por padrao.
    """
    sorted_quotes, publish_ts = _sorted_by_publish(quotes)
    idx = _prevailing_index(publish_ts, timestamp, lag_seconds)
    if idx < 0:
        raise ValueError("nenhuma quote anterior ao timestamp informado")
    return sorted_quotes[idx]


def _prevailing_index(quote_timestamps: Sequence[float], timestamp: float, lag_seconds: float) -> int:
    target = timestamp - lag_seconds
    return bisect.bisect_right(quote_timestamps, target) - 1


def classify_lee_ready(trades: Sequence[SimulatedTrade], quotes: Sequence[Quote],
                        lag_seconds: float = 0.0) -> List[Side]:
    """Classifica o lado agressor de cada trade pelo algoritmo de Lee & Ready.

    1. Quote rule: preco do trade > mid vigente (publicamente visivel) ->
       "buy"; < mid -> "sell".
    2. Tick test (desempate quando preco do trade == mid vigente): preco subiu
       em relacao ao trade anterior -> "buy"; desceu -> "sell"; preco igual ao
       trade anterior (zero-tick) -> propaga o rotulo do trade anterior.
    """
    sorted_quotes, publish_ts = _sorted_by_publish(quotes)
    labels: List[Side] = []
    last_label: Optional[Side] = None
    last_price: Optional[float] = None

    for trade in trades:
        idx = _prevailing_index(publish_ts, trade.timestamp, lag_seconds)
        mid = sorted_quotes[idx].mid if idx >= 0 else trade.mid_before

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
