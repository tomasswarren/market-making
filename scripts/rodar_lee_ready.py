"""Fase 2: roda o algoritmo de Lee & Ready sobre o mercado sintetico e mede a
taxa de erro contra o ground truth do simulador -- produz as figuras/numeros de
book/fase2_lee_ready.qmd.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import DATA_DIR, FIGURES_DIR, ensure_dirs

from mm_acoes.data.persistence import load_simulation
from mm_acoes.data.trade_classification import (
    classify_lee_ready,
    confusion_matrix,
    misclassification_by_group,
    misclassification_rate,
)


def _fig_confusion_matrix(matrix):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    labels = ["buy", "sell"]
    data = np.array([[matrix[g][p] for p in labels] for g in labels])
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("previsto (Lee-Ready)")
    ax.set_ylabel("verdade (simulador)")
    ax.set_title("Matriz de confusao")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{data[i, j]:,}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase2_matriz_confusao.png", dpi=130)
    plt.close(fig)


def _fig_error_by_group(by_regime, by_trader_type):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(by_regime.keys(), [v * 100 for v in by_regime.values()], color=["steelblue", "crimson"])
    axes[0].set_title("Erro de classificacao por regime")
    axes[0].set_ylabel("taxa de erro (%)")

    axes[1].bar(by_trader_type.keys(), [v * 100 for v in by_trader_type.values()], color=["darkorange", "seagreen"])
    axes[1].set_title("Erro de classificacao por tipo de trader")
    axes[1].set_ylabel("taxa de erro (%)")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase2_erro_por_grupo.png", dpi=130)
    plt.close(fig)


def _fig_error_vs_distance_to_mid(trades, predicted, ground_truth):
    distances = np.array([abs(t.price - t.mid_before) for t in trades])
    errors = np.array([p != g for p, g in zip(predicted, ground_truth)])

    edges = np.quantile(distances, np.linspace(0, 1, 11))
    edges[-1] += 1e-9
    bin_idx = np.digitize(distances, edges[1:-1])
    rates = [errors[bin_idx == b].mean() if np.any(bin_idx == b) else np.nan for b in range(10)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, 11), [r * 100 for r in rates], marker="o", color="black")
    ax.set_xlabel("decil de distancia |preco - mid|")
    ax.set_ylabel("taxa de erro (%)")
    ax.set_title("Erro do Lee-Ready cresce perto do mid (trades ambiguos)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase2_erro_vs_distancia.png", dpi=130)
    plt.close(fig)


def _fig_error_vs_lag(trades, quotes, ground_truth):
    lags = [0.0, 1.0, 5.0, 10.0, 30.0, 60.0]
    rates = []
    for lag in lags:
        pred = classify_lee_ready(trades, quotes, lag_seconds=lag)
        rates.append(misclassification_rate(pred, ground_truth) * 100)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lags, rates, marker="o", color="black")
    ax.set_xlabel("lag_seconds (defasagem da quote usada)")
    ax.set_ylabel("taxa de erro (%)")
    ax.set_title("Erro do Lee-Ready cresce com a defasagem da quote vigente")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fase2_erro_vs_lag.png", dpi=130)
    plt.close(fig)


def main():
    ensure_dirs()
    simulation = load_simulation(DATA_DIR)
    trades, quotes = simulation.trades, simulation.quotes

    predicted = classify_lee_ready(trades, quotes)
    ground_truth = [t.aggressor_side for t in trades]

    overall_rate = misclassification_rate(predicted, ground_truth)
    by_regime = misclassification_by_group(predicted, ground_truth, [t.regime for t in trades])
    by_trader_type = misclassification_by_group(predicted, ground_truth, [t.trader_type for t in trades])
    matrix = confusion_matrix(predicted, ground_truth)

    print(f"taxa de erro global: {overall_rate:.2%}")
    print(f"taxa de erro por regime: {by_regime}")
    print(f"taxa de erro por tipo de trader: {by_trader_type}")
    print(f"matriz de confusao: {matrix}")

    _fig_confusion_matrix(matrix)
    _fig_error_by_group(by_regime, by_trader_type)
    _fig_error_vs_distance_to_mid(trades, predicted, ground_truth)
    _fig_error_vs_lag(trades, quotes, ground_truth)
    print(f"figuras salvas em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
