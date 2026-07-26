"""Fundamental latente (jump-diffusion, mecanismo mantido do design anterior)
e o UNICO canal legitimo pelo qual informacao entra no motor de Hawkes:
precisao de sinal heterogenea por ordem (continuo, nao mais um knob binario
informado/ruido), tamanho de ordem escalado pela conviccao do trader (o
unico canal causal precisao->impacto, via profundidade de book consumida --
NUNCA uma formula de impacto direta), e um tilt agregado que inclina
TAXAS DE CHEGADA (nao preco) na direcao de F_t vs M_t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SignalPrecisionDistribution:
    """Precisao de sinal por ordem/trader como um CONTINUUM (Beta reescalada
    para [lo, hi]), nao um unico `signal_precision` global por regime -- mais
    proximo do continuum original de Kyle (1985) do que de uma dicotomia
    binaria informado/ruido."""
    alpha: float = 2.0
    beta: float = 4.0
    lo: float = 0.5
    hi: float = 1.0

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        raw = rng.beta(self.alpha, self.beta, size=n)
        return self.lo + raw * (self.hi - self.lo)

    def mean(self) -> float:
        raw_mean = self.alpha / (self.alpha + self.beta)
        return self.lo + raw_mean * (self.hi - self.lo)

    def quantile(self, q: float) -> float:
        """Usado para o limiar do bucket derivado `trader_type` ("informed" =
        top-quartil de precisao sorteada) -- descritivo, nao causal (ver
        `simulator.py`)."""
        raw_q = stats.beta.ppf(q, self.alpha, self.beta)
        return self.lo + raw_q * (self.hi - self.lo)


def fundamental_step(f_t: float, sigma_step: float, jump_rate_per_step: float, jump_vol: float,
                      dt: float, rng: np.random.Generator) -> float:
    """Um passo do fundamental F_t (jump-diffusion), com `dt` VARIAVEL --
    necessario porque o motor agora e orientado a eventos de Hawkes (tempos
    entre eventos sao aleatorios, nao um passo fixo de 1 segundo como no
    design antigo). `sigma_step` e a vol por raiz-de-segundo; escalada aqui
    por sqrt(dt) para o intervalo efetivamente decorrido."""
    z = rng.standard_normal()
    f_t = f_t * math.exp(sigma_step * math.sqrt(dt) * z - 0.5 * (sigma_step ** 2) * dt)
    if rng.random() < jump_rate_per_step * dt:
        jump = rng.standard_normal() * jump_vol
        f_t = f_t * math.exp(jump)
    return f_t


def draw_order_size(base_size: float, precision: float, kappa: float, rng: np.random.Generator) -> float:
    """Tamanho da ordem cresce com a conviccao do trader (`precision`, tipicamente
    em [0.5, 1]): scale = 1 + kappa*(precision - 0.5). Este e o UNICO canal
    causal ligando precisao a impacto de preco -- via quanto volume real a
    ordem consome ao andar pelo book (`lob.py::market_order`), nunca uma
    formula de impacto direta. Ruido log-normal multiplicativo evita tamanho
    deterministico dado `precision` (tambem da variacao genuina para o teste
    de impacto-vs-tamanho em `diagnostics/stylized_facts.py`)."""
    scale = 1.0 + kappa * (precision - 0.5)
    noise = rng.lognormal(mean=0.0, sigma=0.3)
    return base_size * scale * noise


def aggregate_info_tilt(f_t: float, m_t: float, precision_mean: float, scale: float) -> float:
    """Multiplicador aplicado a baseline_MB (e seu reciproco a baseline_MS):
    exp(precision_mean * tanh((F_t - M_t) / scale)).

    Este e o UNICO ponto em que F_t/M_t toca o motor de Hawkes -- desloca
    TAXAS DE CHEGADA relativas de compra/venda a mercado, nunca preco
    diretamente. `precision_mean` (nivel populacional, nao um flag por
    trade) controla a forca do vies: quanto mais informativo o regime em
    media, mais forte a inclinacao na direcao correta. Limitado via tanh +
    exp para ficar sempre positivo e nunca dominar de forma degenerada."""
    x = math.tanh((f_t - m_t) / scale)
    return math.exp(precision_mean * x)
