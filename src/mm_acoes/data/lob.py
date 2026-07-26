"""Livro de ofertas (LOB) sintetico -- convencao queue-reactive (Huang & Rosenbaum
2015): volume agregado por nivel de preco, sem identidade/FIFO de ordem
individual, `n_levels` niveis de profundidade rastreados por lado.

Bid/ask emergem do estado real do book, e o impacto de preco de uma ordem
agressiva emerge de quanto volume ela realmente consome ao andar pelos
niveis -- nao de uma equacao de impacto. Uma ordem grande anda mais
niveis, logo produz mais impacto; a relacao entre tamanho e impacto e uma
SAIDA do motor, nao uma entrada.

Cada nivel tambem pode ter uma RESERVA OCULTA (ordens iceberg): parte do
volume postado fica invisivel para qualquer observador externo
(`queue_volume`/`snapshot` so reportam a fatia visivel, fiel ao que dado
de mercado real mostra) e so e revelada quando a fatia visivel daquele
nivel se esgota e ainda falta volume para preencher uma ordem a mercado.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

BookSide = str    # "bid" | "ask" -- lado do BOOK (onde a oferta resta)
Aggressor = str   # "buy" | "sell" -- lado do AGRESSOR (quem inicia o trade)


def default_steady_state_depth(level_idx: int, base_volume: float = 500.0, decay: float = 0.85) -> float:
    """Profundidade "tipica" usada apenas para semear um nivel recem-revelado
    depois que o touch anda (nunca observada diretamente pelo book em si) --
    decai com a distancia do touch, fato estilizado real de forma media do
    livro de ofertas."""
    return base_volume * (decay ** level_idx)


@dataclass(frozen=True)
class LOBConfig:
    n_levels: int = 10
    tick_size: float = 0.01
    base_level_volume: float = 500.0
    level_decay: float = 0.85
    max_levels_walked_safety: int = 50
    iceberg_probability: float = 0.15
    iceberg_visible_fraction_range: Tuple[float, float] = (0.10, 0.40)

    def steady_state_depth(self, level_idx: int) -> float:
        return default_steady_state_depth(level_idx, self.base_level_volume, self.level_decay)


@dataclass(frozen=True)
class Fill:
    price: float
    volume: float
    level_idx: int   # niveis andados a partir do touch ORIGINAL desta ordem (0 = no touch)


class LimitOrderBook:
    """Book de 2*n_levels niveis (bid+ask), indexado relativo ao touch de cada
    lado (nivel 0 = melhor preco daquele lado). O touch anda em dois sentidos:
    - "deplete" (pra pior): quando o nivel 0 esvazia (visivel E oculto
      esgotados por market order ou cancel total), a janela desliza
      afastando o touch do centro do book, revelando um novo nivel mais
      profundo (semeado por `steady_state_depth`, sem reserva oculta).
    - "improve" (pra melhor): uma ordem a limite dentro do spread aperta o
      touch por 1 tick; a janela desliza na direcao oposta, o nivel mais
      profundo cai fora da janela rastreada (documentado: profundidade alem
      de `n_levels` nao e rastreada explicitamente).
    """

    def __init__(self, config: LOBConfig, mid0: float, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        tick = config.tick_size
        center = round(mid0 / tick) * tick
        self._bid_price0 = center - tick
        self._ask_price0 = center + tick
        self._bid_vol = np.array([config.steady_state_depth(i) for i in range(config.n_levels)], dtype=float)
        self._ask_vol = np.array([config.steady_state_depth(i) for i in range(config.n_levels)], dtype=float)
        self._bid_hidden = np.zeros(config.n_levels, dtype=float)
        self._ask_hidden = np.zeros(config.n_levels, dtype=float)
        self.deep_walk_count = 0

    def _price0(self, side: BookSide) -> float:
        return self._bid_price0 if side == "bid" else self._ask_price0

    def _vol(self, side: BookSide) -> np.ndarray:
        return self._bid_vol if side == "bid" else self._ask_vol

    def _hidden(self, side: BookSide) -> np.ndarray:
        return self._bid_hidden if side == "bid" else self._ask_hidden

    def best_bid(self) -> float:
        return self._bid_price0

    def best_ask(self) -> float:
        return self._ask_price0

    def mid(self) -> float:
        return (self._bid_price0 + self._ask_price0) / 2.0

    def spread(self) -> float:
        return self._ask_price0 - self._bid_price0

    def level_price(self, side: BookSide, level_idx: int) -> float:
        tick = self.config.tick_size
        p0 = self._price0(side)
        return p0 - level_idx * tick if side == "bid" else p0 + level_idx * tick

    def queue_volume(self, side: BookSide, level_idx: int) -> float:
        """Volume VISIVEL num nivel -- o que qualquer dado de mercado real
        mostraria. Nao inclui reserva oculta (ver `hidden_volume`)."""
        return float(self._vol(side)[level_idx])

    def hidden_volume(self, side: BookSide, level_idx: int) -> float:
        """Reserva oculta (iceberg) num nivel -- GROUND TRUTH do simulador,
        nao observavel por um participante de mercado real. Existe aqui so
        para validar o mecanismo (testes/diagnosticos)."""
        return float(self._hidden(side)[level_idx])

    def total_depth(self, side: BookSide) -> float:
        return float(np.sum(self._vol(side)))

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """Profundidade VISIVEL por nivel (bid, ask) -- fiel ao que dado de
        mercado real mostraria, reserva oculta excluida de proposito."""
        return self._bid_vol.copy(), self._ask_vol.copy()

    def _split_iceberg(self, volume: float) -> Tuple[float, float]:
        """Decide se uma ordem a limite e um iceberg: com
        `iceberg_probability`, so uma fracao do volume fica visivel; o
        resto vira reserva oculta naquele nivel. Retorna (visivel, oculto)."""
        if self.config.iceberg_probability > 0 and self.rng.random() < self.config.iceberg_probability:
            lo, hi = self.config.iceberg_visible_fraction_range
            frac = self.rng.uniform(lo, hi)
            visible = volume * frac
            return visible, volume - visible
        return volume, 0.0

    def _shift_deplete(self, side: BookSide) -> None:
        tick = self.config.tick_size
        new_deep = self.config.steady_state_depth(self.config.n_levels - 1)
        if side == "bid":
            self._bid_price0 -= tick
            self._bid_vol = np.concatenate((self._bid_vol[1:], [new_deep]))
            self._bid_hidden = np.concatenate((self._bid_hidden[1:], [0.0]))
        else:
            self._ask_price0 += tick
            self._ask_vol = np.concatenate((self._ask_vol[1:], [new_deep]))
            self._ask_hidden = np.concatenate((self._ask_hidden[1:], [0.0]))

    def _normalize(self, side: BookSide) -> None:
        """Garante o invariante nivel-0-tem-volume-visivel-positivo apos
        operacoes que podem esvaziar o touch (cancel), deslizando a janela
        conforme necessario. Reserva oculta no touch tambem conta -- um
        cancelamento so esvazia de fato o nivel se zerar visivel E oculto."""
        guard = 0
        while self._vol(side)[0] <= 1e-9 and self._hidden(side)[0] <= 1e-9 and guard < self.config.max_levels_walked_safety:
            self._shift_deplete(side)
            guard += 1

    def add_limit_order(self, side: BookSide, level_idx: int, volume: float) -> None:
        """Junta `volume` a um nivel JA rastreado (0 = touch atual). Nao
        aperta o spread -- ver `improve` para isso. Sujeito a virar iceberg
        (`_split_iceberg`)."""
        visible, hidden = self._split_iceberg(volume)
        self._vol(side)[level_idx] += visible
        self._hidden(side)[level_idx] += hidden

    def improve(self, side: BookSide, volume: float) -> None:
        """Ordem a limite agressiva o bastante para postar um preco MELHOR
        que o touch atual -- aperta o spread em 1 tick. Se o spread ja esta
        no minimo (1 tick), nao ha espaco para apertar: cai para um join
        comum no nivel 0 em vez de cruzar o book."""
        if self.spread() <= self.config.tick_size + 1e-9:
            self.add_limit_order(side, 0, volume)
            return
        visible, hidden = self._split_iceberg(volume)
        tick = self.config.tick_size
        if side == "bid":
            self._bid_price0 += tick
            self._bid_vol = np.concatenate(([visible], self._bid_vol[:-1]))
            self._bid_hidden = np.concatenate(([hidden], self._bid_hidden[:-1]))
        else:
            self._ask_price0 -= tick
            self._ask_vol = np.concatenate(([visible], self._ask_vol[:-1]))
            self._ask_hidden = np.concatenate(([hidden], self._ask_hidden[:-1]))

    def cancel(self, side: BookSide, level_idx: int, volume: float) -> None:
        """Cancela contra a fila VISIVEL (um participante real so pode
        cancelar o que ele mesmo postou -- aqui, simplificadamente, contra o
        agregado visivel do nivel; reserva oculta so e afetada se o
        cancelamento esgotar o visivel, ver `_normalize`)."""
        vol_arr = self._vol(side)
        vol_arr[level_idx] = max(0.0, vol_arr[level_idx] - volume)
        if level_idx == 0:
            self._normalize(side)

    def market_order(self, aggressor_side: Aggressor, volume: float) -> List[Fill]:
        """Uma compra a mercado consome o lado ASK; uma venda consome o lado
        BID. Anda pelos niveis ate preencher `volume` ou esgotar
        `max_levels_walked_safety` niveis (marcado em `deep_walk_count` --
        preenchimento parcial nesse caso, nao trava). Ao esgotar a fatia
        VISIVEL de um nivel, se houver reserva oculta ali, ela e revelada de
        uma vez (vira visivel) e continua sendo consumida no MESMO nivel de
        preco -- o touch so anda quando visivel e oculto se esgotam juntos."""
        book_side: BookSide = "ask" if aggressor_side == "buy" else "bid"
        fills: List[Fill] = []
        remaining = volume
        walked = 0
        while remaining > 1e-9:
            if walked >= self.config.max_levels_walked_safety:
                self.deep_walk_count += 1
                break
            price = self._price0(book_side)
            vis = self._vol(book_side)
            hid = self._hidden(book_side)

            take = min(remaining, vis[0])
            vis[0] -= take
            remaining -= take
            if take > 0:
                fills.append(Fill(price=price, volume=take, level_idx=walked))

            # normaliza o nivel 0 sempre que a fatia visivel esgota --
            # independente de ainda haver demanda desta ordem: e so o estado
            # correto do book (revela reserva oculta se houver, senao anda o
            # touch), nao uma decisao de preenchimento.
            if vis[0] <= 1e-9:
                if hid[0] > 1e-9:
                    vis[0] = hid[0]
                    hid[0] = 0.0
                else:
                    self._shift_deplete(book_side)
                    walked += 1
        return fills
