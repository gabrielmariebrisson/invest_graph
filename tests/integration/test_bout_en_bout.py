"""Miniature de la chaîne complète : panneau synthétique → scoreur (1 époque) → PPO (1 itération) → déroulé."""
import numpy as np
import pytest

from ig import ppo, scoreur

pytestmark = [pytest.mark.bout_en_bout, pytest.mark.lent]


def test_scoreur_ppo_derouler(fab_panneau, cfg_mini):
    p = fab_panneau()
    idx = list(range(0, 45))
    brut = np.stack([scoreur.predire(scoreur.entrainer(p, idx, g, cfg_mini, epoques=1), p, list(range(p.M)))
                     for g in (0, 1)])
    note, sigma = scoreur.agreger(brut, p.dispo)
    assert np.isfinite(note[p.dispo]).all()

    pol, hist = ppo.entrainer(p, cfg_mini, note, sigma, graine=0, iterations=1)
    assert len(hist) == 1 and np.isfinite(hist[0]["recompense_moy"]) and hist[0]["transitions"] > 0

    serie = ppo.derouler(pol, p, cfg_mini, note, sigma, a0=30, n=6, deterministe=True)
    assert len(serie) == 6
    for s in serie:
        assert np.isfinite([s["r"], s["rp"], s["bench"], s["frais"], s["rotation"], s["c"]]).all()
        assert np.isfinite(s["w"]).all() and (s["w"] >= 0).all()
        assert s["w"].sum() + s["c"] <= 1 + 1e-6
        assert (s["w"][~p.dispo[s["a"]]] == 0).all()
