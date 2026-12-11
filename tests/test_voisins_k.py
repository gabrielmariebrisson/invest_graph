"""Nombre de places de voisins (27/11/2026) : liens nommés à k = 30 (Walmart a jusqu'à 19 fournisseurs membres),
les autres types à k = 5. Des places vides en plus ne doivent rien changer, et chaque type est rogné à ses places
utilisées (coût du GNN proportionnel aux voisins réels)."""
import torch

from ig.reseau import EncodeurGraphe, Lot, relations_de


def _lot(T=2, N=12, R=3, k=5, A=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, N, 4, generator=g)
    m = torch.ones(T, N, dtype=torch.bool)
    m[:, -1] = False
    sect = torch.randint(0, 3, (T, N, 1), generator=g)
    v = torch.randint(0, N, (T, N, R, k), generator=g)
    v[:, :, :, 3:] = -1                       # 3 places utilisées sur 5
    v[:, ::2, 1, 1:] = -1                     # un type plus clairsemé
    w = torch.rand(T, N, R, k, generator=g) * (v >= 0)
    a = torch.rand(T, N, R, k, A, generator=g)
    return Lot(x, m, sect, v, w, attr_v=a)


def _elargir(lot, k):
    T, N, R, k0 = lot.voisins.shape
    v = torch.full((T, N, R, k), -1, dtype=lot.voisins.dtype)
    w = torch.zeros(T, N, R, k)
    a = torch.zeros(T, N, R, k, lot.attr_v.shape[-1])
    v[..., :k0], w[..., :k0], a[..., :k0, :] = lot.voisins, lot.poids_v, lot.attr_v
    return Lot(lot.x, lot.masque, lot.secteur, v, w, attr_v=a)


def test_places_vides_sans_effet():
    torch.manual_seed(0)
    enc = EncodeurGraphe(4, 16, n_groupes=1, n_relations=3, n_attr_aretes=3)
    for p_ in enc.portes:                     # portes non neutres : les attributs comptent
        torch.nn.init.normal_(p_.weight)
    enc.eval()
    lot = _lot()
    with torch.no_grad():
        a, b = enc(lot), enc(_elargir(lot, 30))
    assert torch.allclose(a, b, atol=1e-6)


def test_rognage_par_type():
    lot = _elargir(_lot(), 30)
    rel = relations_de(lot.voisins, lot.poids_v, lot.attr_v)
    assert [v.shape[-1] for v, _, _ in rel] == [3, 3, 3]
    assert all(a.shape[-2] == v.shape[-1] for v, _, a in rel)
    vide = torch.full((2, 12, 1, 30), -1)
    (v, w, a), = relations_de(vide, torch.zeros(2, 12, 1, 30), None)
    assert v.shape[-1] == 1 and a is None
