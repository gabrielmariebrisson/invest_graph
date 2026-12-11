"""Environnement mensuel du RL gestionnaire (contrat v4 : 00 §6.1, 05 §1.1, 09 §9.2), vectorisé sur B chaînes.

Un pas = une décision de fin de mois a :
1. l'agent rend des poids cibles w (somme des actions = 1 − c) et une part de liquidités c ;
2. exécution à l'ouverture suivante (DEC-40) : un ordre de moins de n_min (10 €) est refusé (DEC-36) ; frais =
   spread selon la taille × montant échangé (+ frais_test), commission nulle ; un titre sorti de l'univers est vendu ;
3. le portefeuille est tenu un mois : r = log(V_{m+1}/V_m) − log(B_{m+1}/B_m), B = ^SP500TR (05 §1.1) ;
4. les poids dérivent avec les rendements.
Aucun plafond par action ni par secteur (DEC-63). Nos ordres ne font pas bouger les prix.
"""
from __future__ import annotations

import numpy as np

SPREAD_HORS_UNIVERS = 10e-4


class Executeur:
    def __init__(self, p, cfg, scores=None):
        self.p = p
        c = cfg["couts"]
        self.frais_test = float(c["frais_test"])
        self.n_min = float(c["n_min_eur"])
        self.fx = float(c["c_fx_transfert"])
        self.capital = float(c["capital_initial_eur"])

    def reset(self, a):
        """État initial aux poids du S&P (00 §6.1) pour des chaînes partant des mois a [B]."""
        a = np.asarray(a)
        B = len(a)
        w = self.p.w_idx[a].astype(np.float64).copy()
        return {"a": a.copy(), "w": w, "c": np.zeros(B), "V": np.full(B, self.capital * (1 - self.fx))}

    def pas(self, etat, w_cible, c_cible):
        """Exécute les poids cibles ; renvoie (récompense, infos) et met l'état à jour (mois suivant)."""
        p = self.p
        a = etat["a"]
        w0, _c0, V = etat["w"], etat["c"], etat["V"]
        ret = np.nan_to_num(p.ret[a].astype(np.float64))
        bench = p.bench[a].astype(np.float64)
        cash_r = np.nan_to_num(p.cash[a])
        dispo = p.dispo[a]
        w_c = np.where(dispo, w_cible, 0.0)
        dw = w_c - w0
        # ordre minimal : un ordre de moins de 10 € n'est pas exécuté (EUR ≈ USD pour ce seuil ; V en EUR)
        petit = (np.abs(dw) * V[:, None] < self.n_min) & dispo
        dw = np.where(petit, 0.0, dw)
        w1 = w0 + dw
        # les achats ne peuvent pas dépasser l'argent disponible (ventes + liquidités)
        c1 = 1.0 - w1.sum(1)
        trop = c1 < 0
        if trop.any():
            achats = np.clip(dw, 0, None)
            exces = -c1
            tot = achats.sum(1)
            f = np.where(trop & (tot > 0), np.clip(1 - exces / np.maximum(tot, 1e-12), 0, 1), 1.0)
            dw = np.where(dw > 0, dw * f[:, None], dw)
            w1 = w0 + dw
            c1 = np.maximum(1.0 - w1.sum(1), 0.0)
        spread = np.where(dispo, p.spread[a], SPREAD_HORS_UNIVERS)
        frais = (np.abs(dw) * (spread + self.frais_test)).sum(1)
        rotation = np.abs(dw).sum(1) / 2
        # les frais sont payés sur les liquidités (au plus quelques points de base de découvert transitoire)
        tot = (w1 * (1 + ret)).sum(1) + (c1 - frais) * (1 + cash_r)
        Rp = tot - 1.0
        V1 = V * tot
        r = np.log(tot) - np.log1p(bench)
        # dérive des poids pendant le mois
        w2 = w1 * (1 + ret) / tot[:, None]
        c2 = (c1 - frais) * (1 + cash_r) / tot
        etat.update({"a": a + 1, "w": w2, "c": c2, "V": V1})
        infos = {"rp": Rp, "bench": bench, "frais": frais, "rotation": rotation, "w_exec": w1, "c_exec": c1,
                 "ret": ret}
        return r, infos
