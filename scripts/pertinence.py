"""Test de pertinence du graphe (audit v4, priorité 12), sur les rendements AUTORISÉS seulement.

Périodes (config.yaml) : entraînement = mois de rendement ≤ entrainement_fin hors stress ; validation. La période de
test n'est jamais lue (le panneau ne contient pas ses rendements, ig/periodes.py).

1. Colonnes : chaque mois, corrélation de rang (Spearman) entre la colonne au jour de décision et le rendement du mois
   suivant, après retrait de la moyenne du secteur (IC). Moyenne, t de Student (moyenne / écart-type × √n), part des
   mois de même signe que la moyenne, et même mesure en validation (stabilité).
2. Arêtes : chaque mois, régression en coupe du rendement suivant (net du secteur) sur le rendement d'un mois de
   l'entreprise (mom_1) et sur celui de ses voisins du type r (moyenne pondérée par le rang de force), voisins nets
   du secteur ; coefficient moyen sur les voisins et son t (Fama-MacBeth). Le rendement des voisins est celui du mois
   écoulé, connu au jour de décision.
Sorties : resultats/verification/pertinence_colonnes.csv, pertinence_aretes.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402


def rang(v):
    return pd.Series(v).rank().values


def net_secteur(v, s):
    out = v.copy()
    for g in np.unique(s):
        m = s == g
        out[m] = v[m] - np.nanmean(v[m])
    return out


MIN_OBS = 15   # entreprises avec voisin par mois ; 30 excluait les arêtes rares (fournisseurs ≤ 26 : jamais testée)


def coef_voisins(y, mom, vo, w, idx=None, min_obs=MIN_OBS):
    """Régression en coupe d'un mois : rang(y) ~ rang(mom propre) + rang(mom moyen des voisins, pondéré par w).
    y : rendement suivant des lignes idx ; mom : mom_1 net du secteur pour les N entités ; vo, w : voisins et poids
    des lignes idx. Renvoie (coefficient sur les voisins ou None si moins de min_obs observations, nombre d'obs)."""
    if idx is None:
        idx = np.arange(len(y))
    ok = (vo >= 0) & (w > 0)
    vv = np.where(ok, mom[np.maximum(vo, 0)], np.nan)
    ok &= np.isfinite(vv)
    sw = (w * ok).sum(1)
    nb = np.where(sw > 0, np.nansum(np.where(ok, vv * w, 0), 1) / np.maximum(sw, 1e-12), np.nan)
    m = np.isfinite(nb) & np.isfinite(mom[idx])
    n = int(m.sum())
    if n < min_obs:
        return None, n
    A = np.column_stack([np.ones(n), rang(mom[idx][m]), rang(nb[m])])
    A[:, 1:] = (A[:, 1:] - A[:, 1:].mean(0)) / A[:, 1:].std(0)
    b = np.linalg.lstsq(A, (rang(y[m]) - rang(y[m]).mean()) / rang(y[m]).std(), rcond=None)[0]
    return b[2], n


def main():
    cfg = charger_config()["periodes"]
    p = Panneau(sans=[])
    Xb = np.load(chemin("donnees", "derive", "panneau_brut.npz"))["Xb"]
    sect = p.secteur[:, :, 0] if p.secteur.ndim == 3 else p.secteur
    k_mom = p.colonnes.index("mom_1")
    fin_e = pd.Period(cfg["entrainement_fin"], "M")
    st0, st1 = (pd.Period(x, "M") for x in cfg["stress"])
    v0, v1 = (pd.Period(x, "M") for x in cfg["validation"])
    debut = pd.Period(cfg.get("premier_mois_attributs", "2010-06"), "M")
    periode = {}
    for a in range(p.M - 1):
        mr = p.mois[a] + 1                                   # mois de rendement
        if not np.isfinite(p.bench[a]) or p.mois[a] < debut:
            continue
        if mr <= fin_e and not (st0 <= mr <= st1):
            periode[a] = "entrainement"
        elif v0 <= mr <= v1:
            periode[a] = "validation"
    ic = {k: {"entrainement": [], "validation": []} for k in range(p.F)}
    rel = p.meta["relations"]
    co = {r: {"entrainement": [], "validation": []} for r in range(len(rel))}
    nobs = {r: {"entrainement": [], "validation": []} for r in range(len(rel))}
    for a, per in periode.items():
        d = p.dispo[a] & np.isfinite(p.ret[a]) & (sect[a] >= 0)
        if d.sum() < 100:
            continue
        y = net_secteur(p.ret[a][d].astype(float), sect[a][d])
        ry = rang(y)
        for k in range(p.F):
            x = p.X[a, d, k]
            if np.ptp(x) == 0:
                continue
            c = np.corrcoef(rang(x), ry)[0, 1]
            if np.isfinite(c):
                ic[k][per].append(c)
        idx = np.where(d)[0]
        mom = Xb[a, :, k_mom].astype(float)
        mom_n = np.full(p.N, np.nan)
        mom_n[idx] = net_secteur(np.nan_to_num(mom[idx]), sect[a][idx])
        for r in range(len(rel)):
            b, n = coef_voisins(y, mom_n, p.voisins[a, idx, r, :], p.poids_v[a, idx, r, :], idx)
            if b is not None:
                co[r][per].append(b)
                nobs[r][per].append(n)

    def stats(v):
        v = np.array(v)
        if len(v) < 6:
            return np.nan, np.nan, np.nan, len(v)
        mu = v.mean()
        return mu, mu / v.std(ddof=1) * np.sqrt(len(v)), (np.sign(v) == np.sign(mu)).mean(), len(v)

    lignes = []
    for k, c in enumerate(p.colonnes):
        e, va = stats(ic[k]["entrainement"]), stats(ic[k]["validation"])
        lignes.append((c, *e, *va))
    col = pd.DataFrame(lignes, columns=["colonne", "ic_entr", "t_entr", "stab_entr", "n_entr", "ic_valid", "t_valid",
                                        "stab_valid", "n_valid"])
    col["meme_signe_valid"] = np.sign(col["ic_entr"]) == np.sign(col["ic_valid"])
    col = col.sort_values("t_entr", key=lambda s: -s.abs())
    col.to_csv(chemin("resultats", "verification", "pertinence_colonnes.csv"), index=False)
    lignes = []
    for r, nom in enumerate(rel):
        e, va = stats(co[r]["entrainement"]), stats(co[r]["validation"])
        moy = [np.mean(nobs[r][q]) if nobs[r][q] else np.nan for q in ("entrainement", "validation")]
        lignes.append((nom, *e, *va, *moy))
    ar = pd.DataFrame(lignes, columns=["relation", "coef_entr", "t_entr", "stab_entr", "n_entr", "coef_valid",
                                       "t_valid", "stab_valid", "n_valid", "obs_par_mois_entr",
                                       "obs_par_mois_valid"])
    ar.to_csv(chemin("resultats", "verification", "pertinence_aretes.csv"), index=False)
    print("mois : %s" % pd.Series(list(periode.values())).value_counts().to_dict())
    print("\nColonnes |t| > 3 en entraînement : %d sur %d ; dont même signe en validation : %d"
          % ((col["t_entr"].abs() > 3).sum(), len(col), ((col["t_entr"].abs() > 3) & col["meme_signe_valid"]).sum()))
    print(col.head(25).round(4).to_string(index=False))
    print("\nArêtes (effet des voisins, Fama-MacBeth) :")
    print(ar.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
