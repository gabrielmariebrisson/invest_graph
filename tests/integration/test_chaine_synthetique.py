"""Chaîne panneau synthétique → Panneau → scoreur → poids ; reproduit en miniature le bug du 30/11 (NaN dans W_*)."""
import numpy as np
import pytest
import torch

from ig import scoreur

pytestmark = pytest.mark.integration

TRAIN = list(range(0, 40))
HORS = list(range(40, 50))


def _non_finis_entrees(p):
    """Même contrôle que la barrière scripts/controles_apres_reconstruction.py (point 13)."""
    lus = ["X", "w_idx", "spread", "poids_v"] + [k for k in p.__dict__ if k[:2] in ("Z_", "W_")]
    return {k: int((~np.isfinite(getattr(p, k))).sum()) for k in lus if (~np.isfinite(getattr(p, k))).any()}


def test_chaine_notes_finies_et_poids_somme_un(fab_panneau, cfg_mini):
    p = fab_panneau()
    assert hasattr(p, "W_facteur") and scoreur.dims_graphe(p)["annexes_dims"] == (4,)   # annexe bien branchée
    assert _non_finis_entrees(p) == {}
    m = scoreur.entrainer(p, TRAIN, 0, cfg_mini, epoques=2)
    s = scoreur.predire(m, p, HORS)
    assert s.shape == (len(HORS), p.N) and np.isfinite(s).all()
    w = scoreur.poids_depuis_notes(torch.from_numpy(s), torch.from_numpy(p.w_idx[HORS]).float(),
                                   torch.from_numpy(p.dispo[HORS])).numpy()
    assert np.isfinite(w).all()
    assert np.allclose(w.sum(1), 1, atol=1e-5)
    assert (w[~p.dispo[HORS]] < 1e-6).all()          # rien sur les titres indisponibles


def test_une_note_par_titre_forme_n(fab_panneau, cfg_mini):
    p = fab_panneau()
    m = scoreur.entrainer(p, TRAIN, 0, cfg_mini, epoques=1)
    assert scoreur.predire(m, p, [45]).shape == (1, p.N)
    assert scoreur.predire(m, p, [45])[0].shape == (p.N,)


def test_nan_dans_annexe_barriere_et_modele(fab_panneau, cfg_mini):
    """Bug du 30/11 : un NaN dans W_* est invisible à l'œil, mais (1) la barrière le voit, (2) le modèle devient NaN."""
    p = fab_panneau(nan_annexe=True)
    assert _non_finis_entrees(p) == {"W_facteur": 1}        # la barrière l'aurait attrapé
    m = scoreur.entrainer(p, TRAIN, 0, cfg_mini, epoques=2)
    s = scoreur.predire(m, p, HORS)
    assert not np.isfinite(s).all(), "le NaN de W_ n'a pas contaminé les notes : la barrière serait superflue ?"
    # la contamination est locale au mois du NaN (via le lot) ou globale (via les poids appris) : on la documente
    assert np.isnan(s).any()


def test_agreger_deux_graines(fab_panneau, cfg_mini):
    p = fab_panneau()
    brut = np.stack([scoreur.predire(scoreur.entrainer(p, TRAIN, g, cfg_mini, epoques=1), p, HORS)
                     for g in (0, 1)])
    note, sigma = scoreur.agreger(brut, p.dispo[HORS])
    ok = p.dispo[HORS]
    assert np.isfinite(note[ok]).all() and np.isfinite(sigma[ok]).all()
    assert (sigma[ok] >= 0).all()


def test_agreger_limites():
    dispo = np.ones((2, 5), bool)
    brut = np.full((2, 2, 5), np.nan, np.float32)               # tout NaN : pas d'exception, sortie NaN
    note, sigma = scoreur.agreger(brut, dispo)
    assert note.shape == (2, 5) and np.isnan(note).all()
    brut[:, 0] = np.arange(5)                                   # NaN isolé ignoré, titre indisponible exclu
    brut[0, 0, 2] = np.nan
    dispo[0, 4] = False
    note, sigma = scoreur.agreger(brut, dispo)
    assert np.isnan(note[0, 4]) and np.isfinite(note[0, :4]).all() and (sigma[0, :4] >= 0).all()
