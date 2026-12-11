"""Test de pertinence des arêtes : une arête peu couverte (≈ 20 entreprises par mois) doit être mesurée.

Constat du 27/11/2026 : l'arête « fournisseurs » (au plus 26 entreprises avec un voisin par mois) n'était jamais
testée, car chaque mois exigeait au moins 30 observations (n = 0 dans pertinence_aretes.csv).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from pertinence import coef_voisins  # noqa: E402


def _donnees(n_avec_voisin, N=200, seed=0):
    g = np.random.default_rng(seed)
    mom = g.normal(size=N)
    y = g.normal(size=N)
    vo = np.full((N, 5), -1)
    w = np.zeros((N, 5))
    for i in range(n_avec_voisin):
        vo[i, 0] = (i + 1) % N
        w[i, 0] = 1.0
    return y, mom, vo, w


def test_arete_peu_couverte_mesuree():
    y, mom, vo, w = _donnees(22)
    b, n = coef_voisins(y, mom, vo, w)
    assert n == 22
    assert np.isfinite(b)


def test_trop_peu_d_observations_ignore():
    y, mom, vo, w = _donnees(5)
    b, n = coef_voisins(y, mom, vo, w)
    assert n == 5
    assert b is None


def test_signal_plante_retrouve():
    """Le rendement suit celui du voisin : le coefficient doit être nettement positif."""
    y, mom, vo, w = _donnees(25, seed=1)
    y[:25] = mom[1:26] + 0.1 * np.random.default_rng(2).normal(size=25)
    b, _ = coef_voisins(y, mom, vo, w)
    assert b > 0.5
