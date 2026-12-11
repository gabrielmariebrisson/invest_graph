"""Politique du RL gestionnaire (04 §1.2, DEC-59) : un écart Δ_i par entreprise, centré sur l'indice.

w_i ∝ w_i^S&P · exp(Δ_i) (softmax de log w^S&P + Δ) ; Δ = 0 → l'indice, position de repli.
- Tête partagée entre nœuds : Δ_i = f(plongement_i, contexte), même petit réseau pour chaque entreprise (King et al.).
- Loi : gaussienne sur Δ_i, CENSURÉE sur [−Δ_max, Δ_max] : Δ ≥ Δ_max → exécuté à Δ_max ; Δ ≤ −Δ_max → poids 0 %.
  log π est calculé sur l'action EXÉCUTÉE (après censure), avec la masse des bornes (HRT éq. 5, `07` C18).
- Titres hors univers : masqués dans la loi ; log π et ratio PPO sur la loi masquée (Huang & Ontañón).
- Liquidités : c = c_max · sigmoïde(z), z gaussien (tête globale).
- Critique V(s) sur le plongement moyen, le contexte et la part de liquidités.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.special import log_ndtr

from ig.reseau import EncodeurGraphe, Lot, pooling
from ig.scoreur import lot_annexes

EPS = 1e-6


def caracteristiques(p, a, w_cur, c_cur, note, sigma):
    """Observation par nœud [B,N,f] et globale [B,g] (numpy) pour les mois a [B]."""
    a = np.asarray(a)
    X = p.X[a]
    dispo = p.dispo[a]
    w_idx = p.w_idx[a]
    n = np.nan_to_num(note[a]) / 3.0
    s = np.nan_to_num(sigma[a])
    with np.errstate(divide="ignore", invalid="ignore"):
        ecart = np.where(dispo, np.clip(np.log(np.maximum(w_cur, 1e-8) / np.maximum(w_idx, 1e-12)), -5, 5) / 5, 0)
        taille_idx = np.where(dispo, np.log(np.maximum(w_idx, 1e-12) * dispo.sum(1, keepdims=True)) / 5, 0)
    ctx = p.ctx[a]
    g = np.concatenate([ctx, c_cur[:, None]], 1).astype(np.float32)
    noeud = np.concatenate([X, n[..., None], s[..., None], ecart[..., None], taille_idx[..., None],
                            np.broadcast_to(g[:, None, :], (len(a), p.N, g.shape[1]))], -1)
    noeud = np.where(dispo[..., None], noeud, 0).astype(np.float32)
    return noeud, g


def lot_politique(p, a, noeud):
    a = np.asarray(a)
    return Lot(torch.from_numpy(noeud), torch.from_numpy(p.dispo[a]), torch.from_numpy(p.secteur[a] if p.secteur.ndim >= 2 else p.secteur).long(),
               torch.from_numpy(p.voisins[a]).long(), torch.from_numpy(p.poids_v[a]).float(), **lot_annexes(p, a))


class Politique(nn.Module):
    def __init__(self, f_noeud, f_glob, cfg, n_groupes=1, n_relations=1, n_attr_aretes=0, annexes_dims=()):
        super().__init__()
        P, Q = cfg["ppo"], cfg["portefeuille"]
        d = int(P["dim"])
        self.dmax = float(Q["delta_max"])
        self.c_max = float(Q["c_max"])
        self.ls_min, self.ls_max = float(P["log_std_min"]), float(P["log_std_max"])
        self.enc = EncodeurGraphe(f_noeud, d, n_groupes=n_groupes, n_relations=n_relations,
                                  n_attr_aretes=n_attr_aretes, annexes_dims=annexes_dims)
        self.mu = nn.Linear(d, 1)
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)                      # départ : Δ = 0, l'indice
        self.cash = nn.Sequential(nn.Linear(d + f_glob, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.cash[-1].weight)
        nn.init.constant_(self.cash[-1].bias, float(Q["cash_logit_init"]))
        self.valeur = nn.Sequential(nn.Linear(d + f_glob, d), nn.GELU(), nn.Linear(d, d), nn.GELU(),
                                    nn.Linear(d, 1))
        self.log_std = nn.Parameter(torch.tensor(float(P["log_std_init"])))
        self.log_std_c = nn.Parameter(torch.tensor(float(P["log_std_init"])))

    def forward(self, lot, glob):
        h = self.enc(lot)
        mu = self.mu(h).squeeze(-1)
        gg = torch.cat([pooling(h, lot.masque), glob], -1)
        return mu, self.cash(gg).squeeze(-1), self.valeur(gg).squeeze(-1)

    def stds(self):
        return (self.log_std.clamp(self.ls_min, self.ls_max).exp(),
                self.log_std_c.clamp(self.ls_min, self.ls_max).exp())

    # --- loi censurée
    def log_prob(self, mu, mu_c, delta, z, masque):
        std, std_c = self.stds()
        d = self.dmax
        haut = delta >= d - EPS
        bas = delta <= -d + EPS
        lp_in = -0.5 * ((delta - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)
        lp_hi = log_ndtr(-(d - mu) / std)
        lp_lo = log_ndtr((-d - mu) / std)
        lp = torch.where(haut, lp_hi, torch.where(bas, lp_lo, lp_in))
        lp = (lp * masque).sum(-1)
        if self.c_max > 0:
            lp = lp + (-0.5 * ((z - mu_c) / std_c) ** 2 - torch.log(std_c) - 0.5 * math.log(2 * math.pi))
        return lp

    def entropie(self, masque):
        std, std_c = self.stds()
        e = (0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std)) * masque.sum(-1)
        return e + (0.5 + 0.5 * math.log(2 * math.pi) + torch.log(std_c) if self.c_max > 0 else 0.0)

    @torch.no_grad()
    def agir(self, lot, glob, deterministe=False):
        mu, mu_c, v = self(lot, glob)
        std, std_c = self.stds()
        if deterministe:
            delta, z = mu, mu_c
        else:
            delta, z = mu + std * torch.randn_like(mu), mu_c + std_c * torch.randn_like(mu_c)
        delta = delta.clamp(-self.dmax, self.dmax) * lot.masque
        lp = self.log_prob(mu, mu_c, delta, z, lot.masque)
        return delta, z, lp, v

    def poids(self, delta, z, w_idx, masque):
        """(Δ, z) exécutés → poids des actions [B,N] (numpy) et liquidités [B]."""
        delta, z, w_idx, masque = (np.asarray(x) for x in (delta, z, w_idx, masque))
        actif = masque & (delta > -self.dmax + EPS)
        logits = np.where(actif, np.log(np.maximum(w_idx, 1e-12)) + delta, -np.inf)
        vide = ~actif.any(1)
        logits[vide] = np.where(masque[vide], np.log(np.maximum(w_idx[vide], 1e-12)), -np.inf)
        m = logits.max(1, keepdims=True)
        e = np.where(np.isfinite(logits), np.exp(logits - m), 0.0)
        w = e / e.sum(1, keepdims=True)
        c = self.c_max / (1 + np.exp(-z)) if self.c_max > 0 else np.zeros(len(w))
        return w * (1 - c)[:, None], c
