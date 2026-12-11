"""Audit D3 : le modèle ne lit que les champs autorisés du panneau (jamais « radie », symboles, positions d'affichage,
méta-données ni rendements futurs dans l'observation)."""
import numpy as np

from ig import politique

AUTORISES = {"X", "dispo", "w_idx", "ctx", "secteur", "voisins", "poids_v", "N"}
# champs facultatifs autorisés (attributs de temps des arêtes, nœuds annexes) : absents du panneau factice
FACULTATIFS = {"attr_v"} | {p + t for p in ("Z_", "W_") for t in ("secteur", "facteur", "theme", "fonds", "banque", "region", "etat")}


class PanneauFactice:
    def __init__(self, M=3, N=4, F=5, R=2, k=3):
        rng = np.random.default_rng(0)
        self._d = {"X": rng.random((M, N, F), dtype=np.float32) - 0.5, "dispo": np.ones((M, N), bool),
                   "w_idx": np.full((M, N), 1 / N, np.float32), "ctx": np.zeros((M, 2), np.float32),
                   "secteur": np.zeros((M, N, 2), np.int32), "voisins": np.full((M, N, R, k), -1, np.int32),
                   "poids_v": np.zeros((M, N, R, k), np.float32), "N": N}

    def __getattr__(self, nom):
        if nom.startswith("_"):
            raise AttributeError(nom)
        if nom in FACULTATIFS:
            raise AttributeError(nom)
        if nom not in AUTORISES:
            raise AssertionError("le modèle lit un champ non autorisé : %s" % nom)
        return self._d[nom]


def test_observation_et_lot_n_utilisent_que_les_champs_autorises():
    p = PanneauFactice()
    a = np.array([0, 1])
    noeud, g = politique.caracteristiques(p, a, np.full((2, 4), 0.25), np.zeros(2), np.zeros((3, 4)), np.zeros((3, 4)))
    lot = politique.lot_politique(p, a, noeud)
    assert noeud.shape[:2] == (2, 4) and lot is not None


def test_sources_retirables_declarees():
    """DEC-84 : chaque source ajoutée les 27-28/11/2026 peut être retirée pour une ablation."""
    from ig.donnees.panneau import Panneau
    for s in ("vtnic", "inities", "y9c", "ritter", "fluidite", "gpr", "cli", "metro", "evenements", "fnspid", "facteurs_plus", "jkp", "cape", "regions", "aqr", "texte_10k"):
        assert s in Panneau.SOURCES_RETIRABLES, s
