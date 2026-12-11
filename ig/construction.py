"""Construction du portefeuille à partir des notes (11/12/2026, rapport_20261211 : 02 §6 choix 2 et 6, 05 §4 et §6).

Le portefeuille d'origine w ∝ w_idx · exp(m·s) (scoreur.poids_depuis_notes, ppo_reduit.poids) a un poids actif
proportionnel au poids d'indice : sans plafond ni budget, le risque actif se concentre sur les mégacaps bien notées
(Apple 17-21 % en 2020 pour 7 % d'indice). Options, toutes long seulement, somme 1, centrées sur l'indice :
- « softmax »  : l'origine ;
- « plafond »  : softmax puis |w_i − w_idx,i| ≤ plafond (surpondération seulement ; la sous-pondération est déjà bornée
                 par −w_idx,i), l'excédent retiré redistribué au prorata des poids d'indice des titres non plafonnés ;
- « te »       : softmax avec m choisi par dichotomie pour que l'erreur de suivi EX ANTE annuelle = cible
                 (budget de risque actif, Grinold-Kahn ; Clarke-de Silva-Thorley) ;
- « te_plafond » : les deux.
Covariance ex ante : rendements des 36 derniers mois PASSÉS (mois < a), mélange 50/50 entre la covariance d'échantillon
et une matrice à corrélation constante (Ledoit-Wolf), calculée sans former la matrice N × N.
Combinaison des graines (choix 2) : `combiner(brut, dispo, mode)` — « zscore » (origine : z-score par graine puis
moyenne, échelle apprise perdue) ou « brut » (moyenne des notes brutes, échelle apprise gardée).
"""
from __future__ import annotations

import numpy as np


def softmax_indice(s, w_idx, d, m=1.0):
    lg = np.where(d, np.log(np.maximum(np.nan_to_num(w_idx), 1e-12)) + m * np.nan_to_num(s), -np.inf)
    if not np.isfinite(lg).any():
        return np.zeros_like(w_idx, dtype=np.float64)
    w = np.exp(lg - lg[np.isfinite(lg)].max())
    return w / w.sum()


def indice_normalise(w_idx, d):
    wi = np.where(d, np.nan_to_num(w_idx), 0.0).astype(np.float64)
    return wi / wi.sum() if wi.sum() > 0 else wi


def plafonner(w, wi, d, plafond):
    """|w − wi| ≤ plafond sur les surpondérations ; somme 1 ; long seulement."""
    w = w.copy()
    for _ in range(50):
        trop = d & (w - wi > plafond + 1e-12)
        if not trop.any():
            break
        exces = float((w[trop] - wi[trop] - plafond).sum())
        w[trop] = wi[trop] + plafond
        libres = d & ~trop & (w - wi < plafond - 1e-12)
        base = wi[libres]
        if base.sum() <= 0:
            break
        w[libres] += exces * base / base.sum()
    w = w / w.sum()
    if (w - wi)[d].max() > plafond + 1e-6:                     # relecteur-code : non-convergence signalée
        import warnings
        warnings.warn("plafonner : plafond dépassé de %.2e (aucun titre libre)" % ((w - wi)[d].max() - plafond))
    return w


class RisqueActif:
    """Erreur de suivi ex ante d'un écart Δ à partir des rendements PASSÉS (mois < a)."""

    def __init__(self, ret, a, d, fenetre=36, melange=0.5):
        # ret[b] = rendement du mois qui SUIT la décision b ; ret[a − 1] court jusqu'à l'ouverture e_a (après la
        # décision) → exclu : décisions a−1−36 … a−2
        R = ret[max(0, a - 1 - fenetre):max(a - 1, 0)][:, d].astype(np.float64)
        ok = np.isfinite(R).mean(0) >= 0.8
        R = np.where(np.isfinite(R), R, np.nanmean(np.where(np.isfinite(R), R, np.nan), 0))
        R = np.nan_to_num(R)
        self.ok = ok
        X = R - R.mean(0)
        self.X = X / np.sqrt(max(len(X) - 1, 1))
        self.sd = np.sqrt((self.X ** 2).sum(0))
        # titres avec < 80 % d'historique (relecteur-code) : risque NUL sinon → surpondérés sans coût par « te » ;
        # écart-type imputé = médiane des titres renseignés, et colonne d'échantillon mise à 0 (corrélation constante)
        if (~ok).any() and ok.any():
            self.X[:, ~ok] = 0.0
            self.sd[~ok] = np.median(self.sd[ok])
        sdp = np.maximum(self.sd, 1e-9)
        C = (self.X.T @ self.X) if X.shape[1] <= 1200 else None
        if C is not None:
            corr = C / np.outer(sdp, sdp)
            n = len(sdp)
            self.rbar = float((corr.sum() - n) / max(n * (n - 1), 1))
        else:
            self.rbar = 0.3
        self.melange = melange

    def te(self, delta_d):
        """Erreur de suivi ANNUELLE de Δ (restreint aux titres d)."""
        v_s = float(((self.X @ delta_d) ** 2).sum())
        sd_d = self.sd * delta_d
        v_f = self.rbar * float(sd_d.sum()) ** 2 + (1 - self.rbar) * float((sd_d ** 2).sum())
        return float(np.sqrt(max(self.melange * v_f + (1 - self.melange) * v_s, 0.0) * 12))


def construire(s, w_idx, d, mode="softmax", m=1.0, plafond=0.02, te_cible=0.03, risque=None):
    """Poids du portefeuille pour UN mois. `risque` : RisqueActif du mois (modes « te »)."""
    wi = indice_normalise(w_idx, d)
    if mode in ("te", "te_plafond"):
        assert risque is not None, "mode te : RisqueActif requis"

        def te_de(mm):
            w_ = softmax_indice(s, w_idx, d, mm)
            if mode == "te_plafond":
                w_ = plafonner(w_, wi, d, plafond)
            return risque.te((w_ - wi)[d]), w_
        lo, hi = 0.0, 4.0
        if te_de(hi)[0] < te_cible:
            return te_de(hi)[1]
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if te_de(mid)[0] < te_cible:
                lo = mid
            else:
                hi = mid
        return te_de(lo)[1]
    w = softmax_indice(s, w_idx, d, m)
    if mode == "plafond":
        w = plafonner(w, wi, d, plafond)
    return w


def combiner(brut, dispo, mode="zscore"):
    """brut [G, M, N] → note [M, N], σ [M, N]."""
    if mode == "brut":
        with np.errstate(all="ignore"):
            b = np.where(dispo[None], brut, np.nan)
            return np.nanmean(b, 0).astype(np.float32), np.nanstd(b, 0).astype(np.float32)
    from ig.scoreur import agreger
    return agreger(brut, dispo)
