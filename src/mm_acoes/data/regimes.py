"""Choque de regime ('Copom') reimaginado: atua so sobre PRIMITIVOS (auto-
excitacao do Hawkes, saltos do fundamental, distribuicao de precisao de
sinal) -- nunca define diretamente spread ou impacto de preco. lambda,
spread e a decomposicao de spread passam a ser MEDIDOS na simulacao, nao
afirmados por construcao (ver `simulator.py` e `hawkes.py::scale_self_excitation`).

A logica de agendamento (cadeia de Markov de fundo + janela de evento
agendado tipo Copom) e mantida verbatim do design anterior -- so o EFEITO do
regime tóxico muda, nao o mecanismo de quando ele ocorre.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from mm_acoes.data.signals import SignalPrecisionDistribution

RegimeName = str
REGIME_NORMAL: RegimeName = "normal"
REGIME_TOXIC: RegimeName = "toxic"


@dataclass(frozen=True)
class RegimeShockParams:
    name: RegimeName
    excitation_multiplier: float   # escala a diagonal (auto-excitacao) do alpha do Hawkes
    jump_rate_multiplier: float    # escala jump_rate_per_day do fundamental
    jump_vol_multiplier: float     # escala jump_vol do fundamental
    precision_distribution: SignalPrecisionDistribution
    tilt_scale: float              # escala de (F_t - M_t) usada em aggregate_info_tilt


@dataclass(frozen=True)
class RegimeSwitching:
    """Cadencia de regime tóxico. Calibrada para dar amostra suficiente à
    Fase 3 (comparação de λ por regime): com os valores originais (evento
    ~1x/mês, janela de 5% do dia), o regime tóxico ocupava <1% do fluxo e a
    Fase 3 ficava com ~60-80 janelas de 60s tóxicas em 30 dias — amostra
    pequena o bastante para o λ estimado trocar de sinal entre seeds (t~3,
    nada robusto). Eventos mais frequentes e janelas mais longas dão ~350
    janelas tóxicas, com t~7-9 e razão λ_tóxico/λ_normal consistentemente
    >1 entre seeds -- ver book/fase3_kyle_lambda.qmd."""
    p_normal_to_toxic: float = 6e-5     # prob. de transicao por segundo (cadeia de Markov)
    p_toxic_to_normal: float = 5e-3     # >> p_normal_to_toxic -> surtos toxicos curtos
    event_day_probability: float = 1.0 / 10.0   # cadencia tipo Copom (mais frequente que 1x/mes)
    event_window_start_frac: float = 0.55       # fracao do dia (ex: meio da tarde)
    event_window_duration_frac: float = 0.15    # janela mais longa (~1h de sessao de 6h30)


def default_regimes() -> Dict[RegimeName, RegimeShockParams]:
    """Calibracao default.

    Achado empirico que motivou esta calibracao (ver book/fase3_kyle_lambda.qmd):
    testamos inicialmente choques mais agressivos em `excitation_multiplier`
    (mais clustering/rajadas) e em `jump_rate_multiplier`/`jump_vol_multiplier`
    (fundamental mais nervoso) para o regime toxico, esperando que isso
    reforcasse o lambda de Kyle medido. O oposto aconteceu: auto-excitacao e
    DIRECAO-AGNOSTICA (uma rajada de MB pode comecar por acaso e se
    autorreforcar, nao necessariamente na direcao informacionalmente
    correta), entao amplifica-la so acrescenta ruido direcional -- e um
    fundamental mais nervoso faz o alvo que o tilt persegue (F_t) se mover
    mais rapido do que o mecanismo de tilt consegue acompanhar, reduzindo
    `mispricing_aligned`. O canal que de fato funciona (e o unico usado
    aqui) e a distribuicao de precisao de sinal: o regime toxico tem uma
    populacao de traders genuinamente mais informada em media (Beta(10,1),
    media ~0.95, vs. Beta(2,4), media ~0.67) e um tilt mais sensivel
    (tilt_scale menor), sem depender de auto-excitacao ou de saltos maiores
    do fundamental. O resultado medido e uma diferenca real mas MODESTA
    (tipicamente ~1.1-1.3x, nao ordens de magnitude) -- honesto, nao
    construido para impressionar.
    """
    return {
        REGIME_NORMAL: RegimeShockParams(
            name=REGIME_NORMAL, excitation_multiplier=1.0,
            jump_rate_multiplier=1.0, jump_vol_multiplier=1.0,
            precision_distribution=SignalPrecisionDistribution(alpha=2.0, beta=4.0),
            tilt_scale=0.05,
        ),
        REGIME_TOXIC: RegimeShockParams(
            name=REGIME_TOXIC, excitation_multiplier=1.0,
            jump_rate_multiplier=1.0, jump_vol_multiplier=1.0,
            precision_distribution=SignalPrecisionDistribution(alpha=10.0, beta=1.0),
            tilt_scale=0.02,
        ),
    }
