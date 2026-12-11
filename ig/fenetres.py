"""Fenêtres d'entraînement et cible de rang du scoreur, SANS dépendance à torch (11/12/2026 : LightGBM et torch
embarquent deux libomp incompatibles dans un même processus ; les témoins LightGBM importent ce module seul).
Fonctions déplacées telles quelles depuis ig/scoreur.py, qui les réexporte."""
from __future__ import annotations

import numpy as np

from ig.periodes import periode_du_mois


def cible_rangs(p, idx, residuelle=True):
    """Cible de la perte « rang » : rendement du mois suivant, moins la moyenne de son secteur (groupe 0 : FF49) si
    `residuelle`, puis rang gaussien standardisé parmi les titres disponibles du mois (plan du 09/12/2026 : perte en
    coupe transversale, ~500 titres × mois au lieu d'un seul IR par fenêtre). NaN hors titres disponibles."""
    from scipy.stats import norm, rankdata
    out = np.full((len(idx), p.N), np.nan, np.float32)
    for k, a in enumerate(idx):
        d = p.dispo[a] & np.isfinite(p.ret[a])
        if d.sum() < 10:
            continue
        r = p.ret[a].astype(np.float64).copy()
        if residuelle:
            sec = p.secteur[a][..., 0] if p.secteur.ndim == 3 else (p.secteur[a] if p.secteur.ndim == 2 else p.secteur)
            for g in np.unique(sec[d]):
                m_ = d & (sec == g)
                r[m_] -= r[m_].mean()
        rg = rankdata(r[d]) / (d.sum() + 1)
        z = norm.ppf(rg)
        out[k, d] = (z - z.mean()) / max(z.std(), 1e-9)
    return out


def mois_entrainement(p, a, cfg):
    """Indices b < a utilisables pour entraîner le modèle de la décision a (fenêtre la plus récente)."""
    S = cfg["scoreur"]
    # embargo (choix 11, 11/12/2026) : le mois b = a − 1 a un rendement qui court jusqu'à l'ouverture e_a, APRÈS la
    # décision d_a (fuite d'une nuit) ; embargo_mois = 1 l'écarte (0 = comportement d'origine)
    emb = int(S.get("embargo_mois", 0) or 0)
    ok = [b for b in range(a) if periode_du_mois(p.mois[b] + 1, cfg) == "entrainement"
          and p.mois[b] + 1 + emb <= p.mois[a]]
    return ok[-int(S["fenetre_mois"]):]
