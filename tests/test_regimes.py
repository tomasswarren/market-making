from __future__ import annotations

from mm_acoes.data.hawkes import default_hawkes_params, scale_self_excitation
from mm_acoes.data.regimes import REGIME_NORMAL, REGIME_TOXIC, default_regimes


def test_default_regimes_has_normal_and_toxic():
    regimes = default_regimes()
    assert REGIME_NORMAL in regimes
    assert REGIME_TOXIC in regimes


def test_toxic_regime_shocks_are_all_amplifying_or_equal():
    regimes = default_regimes()
    normal, toxic = regimes[REGIME_NORMAL], regimes[REGIME_TOXIC]
    assert toxic.excitation_multiplier >= normal.excitation_multiplier
    assert toxic.jump_rate_multiplier >= normal.jump_rate_multiplier
    assert toxic.jump_vol_multiplier >= normal.jump_vol_multiplier
    assert toxic.precision_distribution.mean() > normal.precision_distribution.mean()


def test_scale_self_excitation_keeps_hawkes_stable_at_default_multiplier():
    # excitation_multiplier=1.8 testado diretamente aqui (nao lido do preset
    # default, que hoje usa 1.0 -- ver docstring de default_regimes(): boost
    # de auto-excitacao mostrou diluir o sinal informacional em vez de
    # reforca-lo, entao o preset recomendado nao usa esse canal). Este teste
    # so valida que `scale_self_excitation` continua estavel quando USADO.
    base_params = default_hawkes_params()
    toxic_params = scale_self_excitation(base_params, multiplier=1.8)
    assert base_params.branching_ratio() < 1.0
    assert toxic_params.branching_ratio() < 1.0
    assert toxic_params.branching_ratio() > base_params.branching_ratio()
