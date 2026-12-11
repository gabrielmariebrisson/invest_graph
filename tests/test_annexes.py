"""Nœuds annexes et attributs de temps des arêtes : invariance par permutation des entreprises (DEC-44)."""
import torch

from ig.reseau import EncodeurGraphe, Lot


def test_invariance_permutation_avec_annexes():
    torch.manual_seed(0)
    T, N, F, R, k = 2, 7, 5, 2, 3
    x = torch.randn(T, N, F)
    m = torch.ones(T, N, dtype=torch.bool)
    sect = torch.randint(0, 3, (T, N))
    vois = torch.randint(0, N, (T, N, R, k))
    pv = torch.rand(T, N, R, k)
    av = torch.rand(T, N, R, k, 3)
    anx = [(torch.randn(T, 4, 3), torch.randn(T, N, 4)), (torch.randn(T, 6, 3), torch.rand(T, N, 6))]
    enc = EncodeurGraphe(F, 16, n_groupes=1, n_relations=R, n_attr_aretes=3, annexes_dims=(3, 3))
    for l_ in enc.portes:                      # portes non triviales pour tester leur effet
        torch.nn.init.normal_(l_.weight)
    h = enc(Lot(x, m, sect, vois, pv, attr_v=av, annexes=anx))
    perm = torch.randperm(N)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(N)
    vois_p = inv[vois[:, perm]]
    anx_p = [(z, w[:, perm]) for z, w in anx]
    h_p = enc(Lot(x[:, perm], m[:, perm], sect[:, perm], vois_p, pv[:, perm], attr_v=av[:, perm], annexes=anx_p))
    assert torch.allclose(h[:, perm], h_p, atol=1e-5)


def test_portes_neutres_au_depart():
    torch.manual_seed(1)
    T, N, F, R, k = 1, 5, 4, 1, 2
    args = (torch.randn(T, N, F), torch.ones(T, N, dtype=torch.bool), torch.zeros(T, N, dtype=torch.long),
            torch.randint(0, N, (T, N, R, k)), torch.rand(T, N, R, k))
    enc = EncodeurGraphe(F, 8, n_relations=R, n_attr_aretes=3)
    h1 = enc(Lot(*args))
    h2 = enc(Lot(*args, attr_v=torch.rand(T, N, R, k, 3)))
    assert torch.allclose(h1, h2, atol=1e-6)
