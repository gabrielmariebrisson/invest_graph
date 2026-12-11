"""Fixtures d'intégration : panneau synthétique PETIT (avec un nœud annexe « facteur »), 1 thread, config minimale."""
import os

import numpy as np
import pytest
import torch

from ig import charger_config

torch.set_num_threads(1)

M, N, K, FZ = 60, 30, 3, 4


def _ecrire(dossier, nan_annexe=False, graine=0):
    from ig.synthetique import panneau_synthetique
    os.makedirs(dossier, exist_ok=True)
    path = panneau_synthetique(os.path.join(dossier, "panneau.npz"), M=M, N=N, F=6, force=0.02, graine=graine)
    z = dict(np.load(path))
    rng = np.random.default_rng(graine + 1)
    z["Z_facteur"] = rng.normal(size=(M, K, FZ)).astype(np.float32)
    w = (rng.random((M, N, K)) * z["dispo"][:, :, None]).astype(np.float32)
    if nan_annexe:
        w[10, 3, 1] = np.nan            # un seul NaN, comme W_etat le 30/11
    z["W_facteur"] = w
    np.savez_compressed(path, **z)
    return path


@pytest.fixture
def fab_panneau(tmp_path):
    from ig.donnees.panneau import Panneau

    def fab(nan_annexe=False, graine=0):
        return Panneau(_ecrire(str(tmp_path / ("p%d_%s" % (graine, nan_annexe))), nan_annexe, graine))
    return fab


@pytest.fixture
def cfg_mini():
    """Périodes du synthétique (2012-06 → 2017-05) ; entraînement jusqu'à 2016-12, validation ensuite."""
    return charger_config(periodes={"premier_mois_attributs": "2012-06", "entrainement_fin": "2016-12",
                                    "stress": ["2010-01", "2010-02"], "validation": ["2017-01", "2017-04"],
                                    "test": ["2017-05", None]},
                          scoreur={"fenetre_mois": 36, "fenetre_min_mois": 24, "graines": 2, "dim": 16, "blocs": 1,
                                   "epoques": 2, "epoques_suite": 1, "processus": 1, "lr": 0.003,
                                   "geler_apres": "2016-12"},
                          ppo={"dim": 16, "iterations": 1, "departs_par_iter": 4, "freres": 2, "epoques": 1,
                               "minibatch": 16, "chaine_mois": 4})
