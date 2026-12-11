"""Scoreur : signal planté, invariance par permutation, walk-forward sans fuite."""
import numpy as np
import torch

from ig import scoreur
from ig.reseau import Lot


def _ic(note, ret, dispo):
    from scipy.stats import spearmanr
    v = []
    for a in range(len(note)):
        ok = dispo[a] & np.isfinite(note[a]) & np.isfinite(ret[a])
        if ok.sum() > 10:
            v.append(spearmanr(note[a, ok], ret[a, ok])[0])
    return np.mean(v)


def test_signal_plante_retrouve(panneau_synth, cfg_synth):
    p = panneau_synth(force=0.02, bruit=0.05)
    idx = list(range(0, 60))
    m = scoreur.entrainer(p, idx, 0, cfg_synth)
    hors = list(range(60, p.M - 1))
    s = scoreur.predire(m, p, hors)
    ic = _ic(s, p.ret[hors], p.dispo[hors])
    assert ic > 0.15, ic
    # contrôle négatif : sans signal planté, l'IC hors échantillon reste proche de 0
    p0 = panneau_synth(force=0.0, bruit=0.05, graine=3)
    m0 = scoreur.entrainer(p0, idx, 0, cfg_synth)
    ic0 = _ic(scoreur.predire(m0, p0, hors), p0.ret[hors], p0.dispo[hors])
    assert abs(ic0) < 0.08, ic0


def test_signal_de_graphe_demande_le_gnn(panneau_synth, cfg_synth):
    """Rendement porté par les voisins de secteur : le GNN doit faire mieux que le modèle sans graphe ni attention."""
    p = panneau_synth(force=0.0, force_graphe=0.02, bruit=0.04, graine=5)
    idx, hors = list(range(0, 60)), list(range(60, p.M - 1))
    ic_g = _ic(scoreur.predire(scoreur.entrainer(p, idx, 0, cfg_synth), p, hors), p.ret[hors], p.dispo[hors])
    sans = scoreur.entrainer(p, idx, 0, cfg_synth, variante={"gnn": False, "attention": False})
    ic_s = _ic(scoreur.predire(sans, p, hors), p.ret[hors], p.dispo[hors])
    assert ic_g > ic_s + 0.05, (ic_g, ic_s)


def test_invariance_permutation(panneau_synth, cfg_synth):
    p = panneau_synth()
    torch.manual_seed(0)
    m = scoreur.Scoreur(p.F, 32)
    m.eval()
    lot = scoreur.lot_numpy(p, [10, 11])
    perm = torch.randperm(p.N)
    inv = torch.argsort(perm)
    vois = inv[lot.voisins.clamp(min=0)]
    vois[lot.voisins < 0] = -1
    lot_p = Lot(lot.x[:, perm], lot.masque[:, perm], lot.secteur[perm], vois[:, perm], lot.poids_v[:, perm])
    with torch.no_grad():
        a, b = m(lot), m(lot_p)
    assert torch.allclose(a[:, perm], b, atol=1e-5)


def test_walk_forward_sans_fuite(panneau_synth, cfg_synth):
    p = panneau_synth()
    plan = scoreur.plan_walk_forward(p, cfg_synth)
    for a, cibles in plan:
        idx = scoreur.mois_entrainement(p, a, cfg_synth)
        assert max(idx) < a and all(p.mois[b] + 1 <= p.mois[a] for b in idx)
        assert all(p.mois[b] + 1 <= p.mois.max() for b in idx)
        # aucun mois de rendement hors entraînement
        assert all(str(p.mois[b] + 1) <= "2018-12" for b in idx)
        assert min(cibles) >= a
