"""Régression SILENCIEUX : flottant publié (actions de la date T2) divisé par la capitalisation ACTUELLE.

Après fusion/émission (FIS 2020-03, GPN, RTX, TFC, IR) le nombre d'actions double et f reste ≈ 0,5 pendant
15 mois ; vrai flottant ≈ 1 (Vanguard N-PORT 2019-2020). Lit le panneau ACTUEL (mmap), uniquement des mois
d'entraînement (≤ 2020-12).
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.rapide]

RACINE = Path(__file__).resolve().parents[2]
NPZ = RACINE / "donnees" / "derive" / "panneau.npz"
META = RACINE / "donnees" / "derive" / "panneau_meta.json"

if not (NPZ.exists() and META.exists()):
    pytest.skip("panneau absent", allow_module_level=True)


@pytest.fixture(scope="module")
def pan():
    meta = json.loads(META.read_text())
    return np.load(NPZ, mmap_mode="r")["flottant"], list(meta["tickers"]), [str(m) for m in meta["mois"]]


def _f(pan, tk, mois_):
    F, tickers, mois = pan
    if tk not in tickers or mois_ not in mois:
        pytest.skip(f"{tk} {mois_} absent")
    assert mois_ <= "2020-12"  # jamais de mois de validation/test
    return float(F[mois.index(mois_), tickers.index(tk)])


@pytest.mark.parametrize("tk,m", [("FIS", "2020-03"), ("GPN", "2020-03"), ("RTX", "2020-09"),
                                  ("TFC", "2020-06")])
# IR 2020-06 retiré (11/12) : 0,65 est le flottant RÉELLEMENT publié en juin 2019 (KKR ≈ 1/3 de Gardner Denver) ;
# l'écart restant avec Vanguard est une autre cause (définition du flottant 10-K ≠ IWF S&P), pas une date mêlée
def test_flottant_apres_fusion(pan, tk, m):
    assert _f(pan, tk, m) >= 0.85


@pytest.mark.parametrize("tk", ["BRK-B", "AMZN", "MA"])
def test_flottant_reel_inferieur_a_1_reste_juste(pan, tk):
    assert 0.70 <= _f(pan, tk, "2020-06") <= 0.92


@pytest.mark.parametrize("tk", ["AAPL", "JPM"])
def test_flottant_complet_reste_juste(pan, tk):
    assert _f(pan, tk, "2020-06") >= 0.95


@pytest.mark.parametrize("tk,m", [("AN", "2013-06"), ("C", "2010-06")])
def test_flottant_bas_reel_pas_mis_a_1(pan, tk, m):
    """Flottant réel bas (ESL chez AutoNation, Trésor chez Citigroup) : plancher 0,3, jamais « inconnu → 1 »
    (auditeur-panneau, 11/12/2026)."""
    assert _f(pan, tk, m) <= 0.5

