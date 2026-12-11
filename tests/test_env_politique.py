"""Environnement et politique : contrôles d'implémentation de `06` §4.2 ter."""
import math

import numpy as np
import torch

from ig.env import Executeur
from ig.politique import Politique, caracteristiques, lot_politique
from ig.reseau import Lot


def _note(p):
    rng = np.random.default_rng(0)
    return rng.normal(size=(p.M, p.N)).astype(np.float32), np.abs(rng.normal(size=(p.M, p.N))).astype(np.float32)


def test_neutre_rend_l_indice(panneau_synth, cfg_synth):
    """Δ = 0 : poids d'indice ; sans frais de rotation, l'écart à l'indice est nul au premier pas."""
    p = panneau_synth()
    ex = Executeur(p, cfg_synth)
    e = ex.reset(np.array([5, 6]))
    r, info = ex.pas(e, p.w_idx[[5, 6]].astype(np.float64), np.zeros(2))
    assert np.allclose(info["frais"], 0)
    assert np.allclose(r, 0, atol=1e-6)


def test_rendement_recalcule_depuis_les_poids(panneau_synth, cfg_synth):
    """DeepPocket : le rendement journalisé doit se retrouver à partir des poids exécutés et des rendements."""
    p = panneau_synth()
    ex = Executeur(p, cfg_synth)
    rng = np.random.default_rng(1)
    e = ex.reset(np.array([10]))
    for _ in range(6):
        a = e["a"].copy()
        w = rng.random((1, p.N)) * p.dispo[a]
        w = 0.9 * w / w.sum()
        r, info = ex.pas(e, w, np.array([0.1]))
        ret = np.nan_to_num(p.ret[a[0]])
        attendu = (info["w_exec"][0] * ret).sum() + (info["c_exec"][0] - info["frais"][0]) * (1 + p.cash[a[0]]) \
            - (info["c_exec"][0] - info["frais"][0])
        attendu -= info["frais"][0]
        assert abs(info["rp"][0] - attendu) < 1e-9
        assert abs(r[0] - (math.log1p(info["rp"][0]) - math.log1p(float(p.bench[a[0]])))) < 1e-9
        assert abs(e["w"].sum() + e["c"].sum() - 1) < 1e-9


def test_ordre_minimal(panneau_synth, cfg_synth):
    p = panneau_synth()
    ex = Executeur(p, cfg_synth)
    e = ex.reset(np.array([3]))
    w = p.w_idx[[3]].astype(np.float64).copy()
    i = int(np.argmax(w))
    w[0, i] += 5e-6                         # 0,5 € sur 99 500 € : refusé
    w /= w.sum()
    _, info = ex.pas(e, w, np.zeros(1))
    assert info["frais"][0] == 0


def test_log_prob_censuree(cfg_synth):
    """La masse aux bornes et la densité intérieure correspondent à un tirage de Monte-Carlo."""
    pol = Politique(4, 2, cfg_synth)
    d = pol.dmax
    mu = torch.tensor([[d - 0.1, -d + 0.05, 0.0]])
    std = pol.stds()[0]
    tir = (mu + std * torch.randn(200000, 3)).clamp(-d, d)
    for j, val in [(0, d), (1, -d)]:
        p_mc = (tir[:, j] == val).float().mean().item()
        delta = torch.tensor([[0.0, 0.0, 0.0]])
        delta[0, j] = val
        mm = torch.zeros(1, 3, dtype=torch.bool)
        mm[0, j] = True
        lp = pol.log_prob(mu, torch.zeros(1), delta, torch.zeros(1), mm) - pol.log_prob(
            mu, torch.zeros(1), delta, torch.zeros(1), torch.zeros(1, 3, dtype=torch.bool))
        assert abs(math.exp(lp.item()) - p_mc) < 0.01, (math.exp(lp.item()), p_mc)


def test_politique_invariance_permutation(panneau_synth, cfg_synth):
    p = panneau_synth()
    note, sigma = _note(p)
    a = np.array([20, 21])
    noeud, glob = caracteristiques(p, a, p.w_idx[a].astype(np.float64), np.zeros(2), note, sigma)
    torch.manual_seed(0)
    pol = Politique(noeud.shape[-1], glob.shape[-1], cfg_synth)
    with torch.no_grad():
        pol.mu.weight.normal_()                # tête non nulle pour que le test porte
    lot = lot_politique(p, a, noeud)
    perm = torch.randperm(p.N)
    inv = torch.argsort(perm)
    vois = inv[lot.voisins.clamp(min=0)]
    lot_p = Lot(lot.x[:, perm], lot.masque[:, perm], lot.secteur[perm], vois[:, perm], lot.poids_v[:, perm])
    g = torch.from_numpy(glob)
    with torch.no_grad():
        mu, mc, v = pol(lot, g)
        mu2, mc2, v2 = pol(lot_p, g)
    assert torch.allclose(mu[:, perm], mu2, atol=1e-5)
    assert torch.allclose(v, v2, atol=1e-5) and torch.allclose(mc, mc2, atol=1e-5)


def test_depart_sur_l_indice(panneau_synth, cfg_synth):
    """À l'initialisation, la politique déterministe rend les poids de l'indice (position de repli)."""
    p = panneau_synth()
    note, sigma = _note(p)
    a = np.array([30])
    noeud, glob = caracteristiques(p, a, p.w_idx[a].astype(np.float64), np.zeros(1), note, sigma)
    pol = Politique(noeud.shape[-1], glob.shape[-1], cfg_synth)
    delta, z, _, _ = pol.agir(lot_politique(p, a, noeud), torch.from_numpy(glob), deterministe=True)
    w, c = pol.poids(delta.numpy(), z.numpy(), p.w_idx[a], p.dispo[a])
    assert c[0] < 0.01
    assert np.allclose(w[0] / w[0].sum(), p.w_idx[a][0], atol=1e-6)
