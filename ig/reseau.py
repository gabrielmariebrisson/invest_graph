"""Encodeur de graphe commun au scoreur (T-12) et au PPO (04 §1.1, 09 §3.3).

- Inductif et invariant aux permutations (DEC-44, King et al.) : même réseau appliqué à chaque nœud, agrégations par
  moyenne, aucune identité de nœud, nombre de nœuds variable (masque).
- GNN relationnel : pour chaque type d'arête (même secteur, corrélation résiduelle), un message moyen des voisins ;
  les deux messages et l'état du nœud passent ENSEMBLE dans un MLP (interaction entre types, Cohen & Frazzini) dont la
  sortie n'est pas contrainte en signe (arêtes « signées », Antón & Polk ; `07` C13).
- Attention libre entre toutes les entreprises du mois (1 bloc, 1 tête), comme AIPM : les liens que personne n'a écrits.
- Attributs de temps des arêtes (09 §4 : ancienneté, variation, âge de l'information) : une porte apprise par type
  d'arête, 2·σ(a·attributs), multiplie la force ; initialisée à 1 (comportement inchangé tant que rien n'est appris).
- Nœuds non-entreprise (09 §3.1 : secteurs, facteurs, thèmes, fonds) : un encodeur par type ; chaque entreprise reçoit
  la moyenne pondérée (poids signés : bêtas, parts détenues) des nœuds auxquels elle est liée.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Lot:
    """Un lot de mois : x [T,N,F], masque [T,N] bool, secteur [N] long, voisins [T,N,k] long (−1 = aucun),
    poids_v [T,N,k]."""

    def __init__(self, x, masque, secteur, voisins, poids_v, attr_v=None, annexes=None):
        self.x, self.masque, self.secteur, self.voisins, self.poids_v = x, masque, secteur, voisins, poids_v
        self.attr_v = attr_v                 # [T,N,R,k,A] ou None
        self.annexes = annexes or []         # liste de (Z [T,K,f], W [T,N,K])

    def to(self, dev):
        return Lot(*(t.to(dev) for t in (self.x, self.masque, self.secteur, self.voisins, self.poids_v)),
                   attr_v=None if self.attr_v is None else self.attr_v.to(dev),
                   annexes=[(z.to(dev), w.to(dev)) for z, w in self.annexes])


def message_secteur(h, masque, secteur):
    """Moyenne des AUTRES membres disponibles du même secteur. h [T,N,d] ; secteur [N] (fixe) ou [T,N] (daté,
    DEC-67) ; −1 = secteur inconnu (aucun message).
    Sommes par groupe avec index_add (et non une matrice one-hot [T,N,K] multipliée par einsum : avec K = 523 villes,
    ce produit renvoyait parfois des NaN sur CPU, sans NaN en entrée — 14/11/2026)."""
    if secteur.dim() == 1:
        secteur = secteur.unsqueeze(0).expand(h.shape[0], -1)
    T, N, d = h.shape
    K = max(int(secteur.max().item()) + 1 if secteur.numel() else 1, 1)
    valide = (masque & (secteur >= 0)).float()                         # [T,N]
    cle = (torch.arange(T, device=h.device).unsqueeze(1) * K + secteur.clamp(min=0)).reshape(-1)
    hv = (h * valide.unsqueeze(-1)).reshape(T * N, d)
    sommes = torch.zeros(T * K, d, dtype=h.dtype, device=h.device).index_add(0, cle, hv)
    nb = torch.zeros(T * K, dtype=h.dtype, device=h.device).index_add(0, cle, valide.reshape(-1))
    connu = (secteur >= 0).float()
    s_i = (sommes[cle].reshape(T, N, d) - h * valide.unsqueeze(-1)) * connu.unsqueeze(-1)
    n_i = (nb[cle].reshape(T, N) - valide) * connu
    return s_i / n_i.clamp(min=1).unsqueeze(-1), (n_i > 0).float().unsqueeze(-1)


def message_voisins(h, voisins, poids_v, masque):
    """Moyenne pondérée (|corrélation|) des k voisins de corrélation résiduelle disponibles."""
    T, N, k = voisins.shape
    idx = voisins.clamp(min=0)
    hv = torch.gather(h, 1, idx.reshape(T, N * k, 1).expand(T, N * k, h.shape[-1])).reshape(T, N, k, -1)
    dispo_v = torch.gather(masque, 1, idx.reshape(T, N * k)).reshape(T, N, k) & (voisins >= 0)
    w = poids_v.abs() * dispo_v.float()
    s = w.sum(-1, keepdim=True)
    return (hv * w.unsqueeze(-1)).sum(2) / s.clamp(min=1e-6), (s > 0).float()


def message_annexe(z_enc, w, masque):
    """z_enc [T,K,d] (nœuds annexes encodés), w [T,N,K] (poids signés) → message [T,N,d] et présence [T,N,1]."""
    s = w.abs().sum(-1, keepdim=True)
    msg = torch.einsum("tnk,tkd->tnd", w, z_enc) / s.clamp(min=1e-6)
    return msg * masque.float().unsqueeze(-1), (s > 0).float()


def groupes_de(secteur):
    """secteur [N] | [T,N] | [T,N,G] → liste de G tableaux de groupes ([N] ou [T,N])."""
    if secteur.dim() == 3:
        return [secteur[..., g] for g in range(secteur.shape[-1])]
    return [secteur]


def relations_de(voisins, poids_v, attr_v=None):
    """voisins [T,N,k] | [T,N,R,k] → liste de R triplets (voisins [T,N,k_r], poids [T,N,k_r], attributs
    [T,N,k_r,A] ou None), chaque type rogné à sa dernière place utilisée dans le lot (k_r ≥ 1) : les liens nommés ont
    30 places, la corrélation 5 ; les places vides ne changent pas le message, seulement son coût."""
    if voisins.dim() == 3:
        voisins, poids_v = voisins.unsqueeze(2), poids_v.unsqueeze(2)
        attr_v = None if attr_v is None else attr_v.unsqueeze(2)
    out = []
    for r in range(voisins.shape[2]):
        v = voisins[:, :, r]
        util = torch.nonzero((v >= 0).reshape(-1, v.shape[-1]).any(0))
        k_r = int(util.max()) + 1 if len(util) else 1
        out.append((v[..., :k_r], poids_v[:, :, r, :k_r], None if attr_v is None else attr_v[:, :, r, :k_r]))
    return out


class EncodeurGraphe(nn.Module):
    """n_groupes : types d'arêtes « même groupe » (secteur FF49, ville du siège…) ;
    n_relations : types d'arêtes « k voisins » (corrélation résiduelle, concurrents TNIC, technologie…).
    Tous les messages et leur présence entrent ENSEMBLE dans le MLP relationnel (interactions entre types)."""

    def __init__(self, f_in, d=64, gnn=True, attention=True, blocs=1, n_groupes=1, n_relations=1,
                 n_attr_aretes=0, annexes_dims=(), dropout=0.0):
        super().__init__()
        self.gnn, self.attention = gnn, attention
        self.n_groupes, self.n_relations = n_groupes, n_relations
        # dropout (plan du 09/12/2026, régularisation) : sur les colonnes et la couche cachée ; à 0, structure identique
        # à l'ancienne (mêmes paramètres, même tirage aléatoire)
        self.entree = (nn.Sequential(nn.Dropout(dropout), nn.Linear(f_in, d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(d, d)) if dropout > 0 else
                       nn.Sequential(nn.Linear(f_in, d), nn.GELU(), nn.Linear(d, d)))
        self.portes = None
        if gnn and n_attr_aretes:
            self.portes = nn.ModuleList([nn.Linear(n_attr_aretes, 1) for _ in range(n_relations)])
            for l_ in self.portes:
                nn.init.zeros_(l_.weight)
                nn.init.zeros_(l_.bias)
        self.enc_annexes = nn.ModuleList([nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
                                          for f in annexes_dims]) if gnn else nn.ModuleList()
        if gnn:
            k = n_groupes + n_relations + len(annexes_dims)
            self.rel = nn.ModuleList([nn.Sequential(nn.Linear((1 + k) * d + k, d), nn.GELU(), nn.Linear(d, d))
                                      for _ in range(blocs)])
        if attention:
            self.ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(blocs)])
            self.att = nn.ModuleList([nn.MultiheadAttention(d, 1, batch_first=True) for _ in range(blocs)])
            self.ln2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(blocs)])
            self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                      for _ in range(blocs)])
        self.blocs = blocs

    def forward(self, lot: Lot):
        m = lot.masque
        h = self.entree(lot.x) * m.unsqueeze(-1)
        for b in range(self.blocs):
            if self.gnn:
                msgs, pres = [h], []
                for grp in groupes_de(lot.secteur):
                    mg, og = message_secteur(h, m, grp)
                    msgs.append(mg)
                    pres.append(og)
                for r_, (vois, pv, av) in enumerate(relations_de(lot.voisins, lot.poids_v, lot.attr_v)):
                    if self.portes is not None and av is not None:
                        pv = pv * 2 * torch.sigmoid(self.portes[r_](av.float()).squeeze(-1))
                    mv, ov = message_voisins(h, vois, pv, m)
                    msgs.append(mv)
                    pres.append(ov)
                for enc_, (z_, w_) in zip(self.enc_annexes, lot.annexes):
                    ma, oa = message_annexe(enc_(z_.float()), w_.float(), m)
                    msgs.append(ma)
                    pres.append(oa)
                h = h + self.rel[b](torch.cat(msgs + pres, -1))
            if self.attention:
                z = self.ln1[b](h)
                # un mois sans aucun titre disponible : on ouvre un titre fictif pour éviter une ligne de −∞
                kpm = ~m
                vide = kpm.all(1)
                if vide.any():
                    kpm = kpm.clone()
                    kpm[vide, 0] = False
                a, _ = self.att[b](z, z, z, key_padding_mask=kpm, need_weights=False)
                h = h + a
                h = h + self.ffn[b](self.ln2[b](h))
            h = h * m.unsqueeze(-1)
        return h


def pooling(h, masque):
    """Moyenne des nœuds disponibles : [T,N,d] → [T,d]."""
    m = masque.float().unsqueeze(-1)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)
