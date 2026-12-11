"""Données synthétiques (DEC-49) : mécanique et signal planté, jamais pour chercher l'alpha.

panneau_synthetique écrit un panneau au même format que ig/donnees/panneau.py :
- le rendement du mois suivant dépend de la colonne 0 des attributs (signal planté, force `force`) ;
- en option, il dépend aussi de la moyenne de la colonne 1 chez les voisins de secteur (signal de graphe).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd


def panneau_synthetique(path, M=96, N=80, F=8, force=0.02, force_graphe=0.0, bruit=0.06, graine=0,
                        debut="2012-06", k=3, n_secteurs=6):
    rng = np.random.default_rng(graine)
    mois = pd.period_range(debut, periods=M, freq="M")
    dispo = rng.random((M, N)) < 0.92
    X = (rng.random((M, N, F)) - 0.5).astype(np.float32)
    X[~dispo] = 0.0
    secteur = rng.integers(0, n_secteurs, N)
    cap = np.exp(rng.normal(0, 1.0, N))[None, :] * np.exp(rng.normal(0, 0.05, (M, N)))
    w_idx = np.where(dispo, cap, 0.0)
    w_idx = (w_idx / w_idx.sum(1, keepdims=True)).astype(np.float32)
    marche = rng.normal(0.008, 0.04, M)
    sig_g = np.zeros((M, N))
    if force_graphe:
        for s in range(n_secteurs):
            m = secteur == s
            sig_g[:, m] = X[:, m, 1].mean(1, keepdims=True) * 2
    ret = marche[:, None] + force * X[:, :, 0] / 0.29 + force_graphe * sig_g / 0.29 + rng.normal(0, bruit, (M, N))
    ret = ret.astype(np.float32)
    bench = (w_idx * ret).sum(1)
    ret[-1] = np.nan
    bench[-1] = np.nan
    voisins = rng.integers(0, N, (M, N, k)).astype(np.int32)
    poids_v = rng.random((M, N, k)).astype(np.float32)
    np.savez_compressed(path, X=X, dispo=dispo, w_idx=w_idx, cap=(cap * dispo).astype(np.float32), ret=ret,
                        bench=bench, cash=np.full(M, 0.001), ctx=np.zeros((M, 4), np.float32), secteur=secteur,
                        voisins=voisins, poids_v=poids_v, spread=np.full((M, N), 5e-4, np.float32),
                        n_membres=dispo.sum(1), sans_cours=np.zeros(M, int), sans_cap=np.zeros(M, int))
    meta = {"mois": [str(m) for m in mois], "tickers": ["S%03d" % i for i in range(N)],
            "colonnes": ["c%d" % i for i in range(F)], "ctx": ["x%d" % i for i in range(4)]}
    with open(path.replace("panneau.npz", "panneau_meta.json"), "w") as f:
        json.dump(meta, f)
    return path
