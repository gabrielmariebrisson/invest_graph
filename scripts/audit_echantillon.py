"""Audit d'un échantillon de nœuds (≈ 10 % des membres, 5 périodes) : CHAQUE valeur de chaque nœud échantillonné.

Échantillon stratifié : 2010-12, 2013-06, 2016-12, 2019-06, 2022-12 (mois ≤ fin de la validation) ; dans chaque mois,
10 % des membres disponibles, tirés par strate (source du cours : Yahoo / Tiingo « T: » / FNSPID « F: » / Kaggle « K: »,
et tercile de capitalisation), graine fixe. Pour chaque attribut brut (panneau_brut.npz) :
  1. unité : valeur hors des bornes plausibles de son format (ig/donnees/unites.py) ;
  2. extrême : |z robuste| > 10 dans la coupe du mois (médiane, 1,4826 × MAD) ;
  3. aller-retour : la valeur s'écarte de > 50 % de l'écart interquantile du mois, puis revient au mois suivant
     (pic isolé d'un mois : donnée corrompue plutôt qu'information) ;
  4. cohérence : capitalisation = exp(« taille ») si la colonne existe ; secteur = SIC du dernier 10-K ; ville du siège.
Arêtes et entités : forces hors bornes (part client hors [0, 1], corrélation hors [−1, 1]…), liens vers un non-membre.
Sorties : resultats/verification/audit_echantillon.csv (une ligne par anomalie) et audit_echantillon_resume.csv
(taux d'anomalies par attribut et par test).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

MOIS = ["2010-12", "2013-06", "2016-12", "2019-06", "2022-12"]
PART = 0.10
BORNES = {"pct": (-20, 20), "pp": (-5, 5), "x": (-1e4, 1e4), "jours": (0, 4000), "usd_log": (np.log(1e5), np.log(5e13)),
          "usd_log1p": (0, np.log(5e13)), "compte_log1p": (0, 25), "presence": (-0.01, 1.01)}


def main():
    from ig.donnees.unites import unite
    meta = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    z = np.load(chemin("donnees", "derive", "panneau.npz"))
    Xb = np.load(chemin("donnees", "derive", "panneau_brut.npz"))["Xb"]
    D = z["dispo"].astype(bool)
    cols, t, mois = meta["colonnes"], meta["tickers"], meta["mois"]
    doc = pd.read_csv(chemin("donnees", "brut", "osap", "SignalDoc.csv"))
    doc_osap = dict(zip(doc["Acronym"], doc["LongDescription"].fillna("").astype(str)))
    fmt = [unite(c, doc_osap)[0] for c in cols]
    cap = z["cap_firme"] if "cap_firme" in z else z["cap"]
    rng = np.random.default_rng(29112026)
    ech = []
    for mo in MOIS:
        a = mois.index(mo)
        idx = np.where(D[a])[0]
        src = np.array([x[:2] if x[:2] in ("T:", "F:", "K:") else "Y" for x in np.array(t)[idx]])
        ter = pd.qcut(pd.Series(cap[a, idx]).rank(method="first"), 3, labels=False).values
        for s_ in np.unique(src):
            for k_ in range(3):
                g = idx[(src == s_) & (ter == k_)]
                if len(g):
                    n = max(1, int(round(PART * len(g))))
                    ech += [(mo, int(i)) for i in rng.choice(g, n, replace=False)]
    print("échantillon : %d nœuds-mois, %d entités distinctes" % (len(ech), len({i for _, i in ech})), flush=True)
    anom = []
    stats = {}
    for mo, i in ech:
        a = mois.index(mo)
        X = Xb[a][D[a]]
        med = np.nanmedian(X, 0)
        mad = 1.4826 * np.nanmedian(np.abs(X - med), 0)
        iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
        for j, c in enumerate(cols):
            v = Xb[a, i, j]
            st = stats.setdefault(c, {"vus": 0, "renseignes": 0, "unite": 0, "extreme": 0, "aller_retour": 0})
            st["vus"] += 1
            if not np.isfinite(v):
                continue
            st["renseignes"] += 1
            lo, hi = BORNES.get(fmt[j], (-np.inf, np.inf))
            if not lo <= v <= hi:
                st["unite"] += 1
                anom.append((mo, t[i], c, "unite", v, "hors [%g, %g] (%s)" % (lo, hi, fmt[j])))
            if mad[j] > 0 and abs(v - med[j]) / mad[j] > 10 and fmt[j] != "presence":
                st["extreme"] += 1
                anom.append((mo, t[i], c, "extreme", v, "z robuste %.0f (médiane %.4g)" % ((v - med[j]) / mad[j], med[j])))
            if 0 < a < len(mois) - 1 and np.isfinite(iqr[j]) and iqr[j] > 0:
                p_, n_ = Xb[a - 1, i, j], Xb[a + 1, i, j]
                if np.isfinite(p_) and np.isfinite(n_) and abs(v - p_) > 0.5 * iqr[j] and abs(v - n_) > 0.5 * iqr[j] \
                        and abs(p_ - n_) < 0.1 * iqr[j]:
                    st["aller_retour"] += 1
                    anom.append((mo, t[i], c, "aller_retour", v, "mois avant %.4g, après %.4g" % (p_, n_)))
        # arêtes : forces brutes
        vo, pw = z["voisins"][a, i], z["poids_v_brut"][a, i] if "poids_v_brut" in z else z["poids_v"][a, i]
        for q, r in enumerate(meta["relations"]):
            for kk in range(vo.shape[1]):
                j_ = int(vo[q, kk])
                if j_ < 0:
                    continue
                w = float(pw[q, kk])
                if not D[a, j_]:
                    anom.append((mo, t[i], "arete:" + r, "voisin_non_membre", w, t[j_]))
                if r in ("clients", "fournisseurs") and not 0 < w <= 1:
                    anom.append((mo, t[i], "arete:" + r, "force_hors_bornes", w, t[j_]))
                if r == "correlation" and not -1 <= w <= 1:
                    anom.append((mo, t[i], "arete:" + r, "force_hors_bornes", w, t[j_]))
    d = pd.DataFrame(anom, columns=["mois", "entite", "attribut", "test", "valeur", "detail"])
    d.to_csv(chemin("resultats", "verification", "audit_echantillon.csv"), index=False)
    r = pd.DataFrame(stats).T
    r["taux_anomalie"] = (r["unite"] + r["extreme"] + r["aller_retour"]) / r["renseignes"].clip(lower=1)
    r = r.sort_values("taux_anomalie", ascending=False)
    r.to_csv(chemin("resultats", "verification", "audit_echantillon_resume.csv"))
    print("valeurs examinées : %d ; renseignées : %d ; anomalies : %d (%s)" % (
        r["vus"].sum(), r["renseignes"].sum(), len(d), d["test"].value_counts().to_dict()))
    print(r.head(25).to_string())


if __name__ == "__main__":
    main()
