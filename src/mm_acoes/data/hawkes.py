"""Processo de Hawkes multivariado (6 dimensoes) para o fluxo de ordens:
compra a mercado (MB), venda a mercado (MS), compra a limite (LB), venda a
limite (LS), cancelamento de compra (CB), cancelamento de venda (CS).

Isto substitui a chegada Poisson pura do simulador antigo. Clustering/
momentum/rajadas de toxicidade emergem da auto- e cross-excitacao do
processo pontual -- NUNCA condicionados a nenhum flag de "informado". Essa
separacao (timing por Hawkes, direcao por sinal -- ver `signals.py`) e o que
quebra a circularidade do design antigo (ver `simulator.py`).

Kernel exponencial com decaimento POR TIPO-FONTE (beta[j], nao beta[i,j]):
uma simplificacao padrao da literatura (o formato/velocidade do kernel de
excitacao nao depende de quem e excitado, so de quem excitou) que preserva a
estrutura de sinais i,j da matriz alpha e permite uma recursao Markoviana
O(36) por evento (nunca uma soma de convolucao completa).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

EVENT_TYPES: Tuple[str, ...] = ("MB", "MS", "LB", "LS", "CB", "CS")
N_EVENT_TYPES = len(EVENT_TYPES)
IDX = {name: i for i, name in enumerate(EVENT_TYPES)}


@dataclass(frozen=True)
class HawkesParams:
    alpha: np.ndarray   # (6,6) -- alpha[i,j]: salto na intensidade de i por evento de tipo j
    beta: np.ndarray    # (6,)  -- beta[j]: taxa de decaimento da excitacao causada por eventos tipo j

    def branching_ratio(self) -> float:
        """Raio espectral de alpha[i,j]/beta[j] -- precisa ser < 1 para o
        processo ser estavel (nao explosivo). Kernel exponencial: uma
        excitacao alpha*exp(-beta*t) integra a alpha/beta ao longo do tempo
        -- o numero esperado de "filhos" tipo i por um evento tipo j."""
        branching_matrix = self.alpha / self.beta[np.newaxis, :]
        eigenvalues = np.linalg.eigvals(branching_matrix)
        return float(np.max(np.abs(eigenvalues)))


def default_excitation_matrix(alpha_self: float = 0.20, alpha_cross_replenish: float = 0.18,
                               alpha_mutual: float = 0.10) -> np.ndarray:
    """Sinais qualitativos consistentes com a literatura (Bacry et al. 2016,
    Toke & Pomponio 2012) -- NAO calibrados contra dado real (projeto e
    100% sintetico por decisao explicita), so plausiveis em sinal/forma:

    - auto-excitacao forte na diagonal (order splitting / clustering / herding)
    - MB (consome ask) excita LS e CB -- reposicao de liquidez no ask +
      reprecificacao/cancelamento no bid, mecanismo de resiliencia do book
    - MS (consome bid) excita LB e CS, espelhado
    - MB e MS mutuamente se excitam, mais fraco que a auto-excitacao (fluxo
      agressivo de ambos os lados tende a se aglomerar em periodos de alta
      atividade)
    """
    a = np.zeros((N_EVENT_TYPES, N_EVENT_TYPES))
    for i in range(N_EVENT_TYPES):
        a[i, i] = alpha_self

    a[IDX["LS"], IDX["MB"]] = alpha_cross_replenish
    a[IDX["CB"], IDX["MB"]] = alpha_cross_replenish
    a[IDX["LB"], IDX["MS"]] = alpha_cross_replenish
    a[IDX["CS"], IDX["MS"]] = alpha_cross_replenish

    a[IDX["MS"], IDX["MB"]] = alpha_mutual
    a[IDX["MB"], IDX["MS"]] = alpha_mutual

    return a


def default_hawkes_params(decay: float = 0.5, **excitation_kwargs) -> HawkesParams:
    alpha = default_excitation_matrix(**excitation_kwargs)
    beta = np.full(N_EVENT_TYPES, decay)
    return HawkesParams(alpha=alpha, beta=beta)


def scale_self_excitation(params: HawkesParams, multiplier: float) -> HawkesParams:
    """Usado pelo choque de regime toxico: escala SO a diagonal (auto-
    excitacao) de alpha, deixando a estrutura de cross-excitacao intacta --
    mais clustering/rajadas, sem inventar um mecanismo novo."""
    alpha = params.alpha.copy()
    diag_idx = np.diag_indices(N_EVENT_TYPES)
    alpha[diag_idx] = alpha[diag_idx] * multiplier
    return HawkesParams(alpha=alpha, beta=params.beta)


class HawkesState:
    """Estado mutavel (acumulador de excitacao R) mais os `params` correntes
    -- `params` e trocavel em tempo real (ex: ao entrar/sair do regime
    toxico) sem resetar `R`: a excitacao acumulada nao desaparece so porque o
    regime mudou, so a forca de acoplamento daqui pra frente muda.

    Internamente usa listas Python puras (nao arrays numpy) para R/alpha/beta:
    profiling mostrou que o overhead de despacho do numpy em arrays de 6
    elementos, chamado dezenas de milhares de vezes no loop de thinning,
    dominava o tempo de execucao -- listas + laco Python simples sao mais
    rapidas nessa escala. `HawkesParams` continua numpy-based (usado por
    `branching_ratio` via `numpy.linalg.eigvals` e pela construcao externa
    das matrizes de excitacao)."""

    def __init__(self, params: HawkesParams):
        self.R = [0.0] * N_EVENT_TYPES
        self.params = params

    @property
    def params(self) -> HawkesParams:
        return self._params

    @params.setter
    def params(self, value: HawkesParams) -> None:
        self._params = value
        self._alpha = value.alpha.tolist()
        self._beta = value.beta.tolist()

    def decayed(self, dt: float) -> List[float]:
        return [self.R[j] * math.exp(-self._beta[j] * dt) for j in range(N_EVENT_TYPES)]

    def advance(self, dt: float) -> None:
        self.R = self.decayed(dt)

    def bump(self, event_type_idx: int) -> None:
        self.R[event_type_idx] += 1.0

    def excitation(self) -> List[float]:
        alpha, R = self._alpha, self.R
        out = [0.0] * N_EVENT_TYPES
        for i in range(N_EVENT_TYPES):
            row = alpha[i]
            total = 0.0
            for j in range(N_EVENT_TYPES):
                total += row[j] * R[j]
            out[i] = total
        return out

    def reset(self) -> None:
        self.R = [0.0] * N_EVENT_TYPES


def next_event(state: HawkesState, baseline, t_now: float, t_max: float,
                rng: np.random.Generator, max_iter: int = 200_000) -> Optional[Tuple[float, int]]:
    """Proximo evento via thinning de Ogata com recursao Markoviana de kernel
    exponencial: o upper bound de uma proposta e a intensidade total NO
    INSTANTE ATUAL (baseline + excitacao corrente), valida porque a
    excitacao so decai entre eventos (nunca cresce sem um evento aceito) e
    `baseline` e tratado como ~constante durante a busca de um candidato
    (muda de verdade so em granularidade de evento aceito -- U-shape/fila/
    regime mudam devagar o bastante pra essa aproximacao valer).

    Retorna None se `t_max` for alcancado sem aceitar nenhum candidato (fim
    do dia) -- e AVANCA `state` ate `t_max` mesmo nesse caso, mantendo o
    acumulador de excitacao correto pro proximo dia/chamada.

    `baseline` pode ser lista ou array -- convertido para lista uma unica vez
    (mesma razao de performance de `HawkesState`: laco Python simples supera
    numpy nessa escala de vetor, chamado com muita frequencia aqui).
    """
    baseline = list(baseline)
    alpha = state._alpha
    beta = state._beta
    t = t_now
    for _ in range(max_iter):
        exc = state.excitation()
        upper = [max(0.0, baseline[i] + exc[i]) for i in range(N_EVENT_TYPES)]
        upper_total = sum(upper)
        if upper_total <= 1e-12:
            state.advance(t_max - t)
            return None

        dt = rng.exponential(1.0 / upper_total)
        t_candidate = t + dt
        if t_candidate >= t_max:
            state.advance(t_max - t)
            return None

        decayed_R = state.decayed(dt)
        true_intensity = [0.0] * N_EVENT_TYPES
        true_total = 0.0
        for i in range(N_EVENT_TYPES):
            row = alpha[i]
            total = baseline[i]
            for j in range(N_EVENT_TYPES):
                total += row[j] * decayed_R[j]
            total = max(0.0, total)
            true_intensity[i] = total
            true_total += total

        if rng.random() <= true_total / upper_total:
            state.R = decayed_R
            probs = [x / true_total for x in true_intensity]
            event_type_idx = int(rng.choice(N_EVENT_TYPES, p=probs))
            state.bump(event_type_idx)
            return t_candidate, event_type_idx

        state.R = decayed_R
        t = t_candidate

    raise RuntimeError(
        "thinning nao convergiu -- verifique se branching_ratio() < 1 (processo pode estar instavel)"
    )
