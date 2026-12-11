"""Contrôle des poids de l'indice reconstitué par le portefeuille réel du fonds Vanguard 500 (N-PORT, 2019 T3 →).

Le fonds réplique le S&P 500 : son poids par titre (pctVal, en % de l'actif net) est la meilleure mesure gratuite du
vrai poids S&P (flottant compris). Chaque ligne est rattachée à une entité du panneau par son CUSIP (8 premiers
caractères, table donnees/derive/cusip_entites.csv) ; les classes d'une même entité sont additionnées. Comparaison au
poids du panneau (w_idx, capitalisation × flottant) à la décision du même mois.
Sortie : resultats/verification/controle_vanguard.csv (date, ticker, poids_vanguard, poids_panneau) + résumé.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees.panneau import Panneau  # noqa: E402


def lire_nport(f):
    t = open(f, errors="ignore").read()
    date = re.search(r"<repPdDate>([^<]+)", t).group(1)
    lignes = []
    for bloc in re.findall(r"<invstOrSec>(.*?)</invstOrSec", t, flags=re.S):
        cu = re.search(r"<cusip>([^<]+)", bloc)
        pv = re.search(r"<pctVal>([^<]+)", bloc)
        ac = re.search(r"<assetCat>([^<]+)", bloc)
        nm = re.search(r"<name>([^<]+)", bloc)
        if cu and pv and ac and ac.group(1) == "EC":
            lignes.append((date, cu.group(1)[:8].upper(), float(pv.group(1)) / 100, nm.group(1) if nm else ""))
    return pd.DataFrame(lignes, columns=["date", "cusip8", "poids", "nom"])


def main():
    p = Panneau(sans=[])
    t = p.meta["tickers"]
    ti = {x: i for i, x in enumerate(t)}
    ce = pd.read_csv(chemin("donnees", "derive", "cusip_entites.csv"))
    c2t = dict(zip(ce["cusip8"].str.upper(), ce["ticker"]))
    mois = [str(m) for m in p.mois]
    res = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "vanguard500", "*NPORT*.xml"))):
        v = lire_nport(f)
        if v.empty:
            continue
        m = str(pd.Period(v["date"].iloc[0], "M"))
        if m not in mois:
            continue
        a = mois.index(m)
        v["ticker"] = v["cusip8"].map(c2t)
        # classes fusionnées : le CUSIP d'une classe secondaire pointe vers sa propre clé ; rattacher au nœud gardé
        v = v.dropna(subset=["ticker"])
        v["i"] = v["ticker"].map(ti)
        v = v.dropna(subset=["i"])
        v["i"] = v["i"].astype(int)
        # une entité absente du mois (classe secondaire fusionnée) : chercher le nœud du même CIK n'est pas possible
        # ici sans CIK ; ces lignes sont signalées
        g = v.groupby("i")["poids"].sum()
        couvert = float(v["poids"].sum())
        for i, w in g.items():
            res.append((m, t[i], w, float(p.w_idx[a, i]) if p.dispo[a, i] else np.nan))
        print("%s : %d lignes Vanguard, %.1f %% du fonds rattaché au panneau" % (m, len(v), 100 * couvert))
    d = pd.DataFrame(res, columns=["mois", "ticker", "poids_vanguard", "poids_panneau"])
    d.to_csv(chemin("resultats", "verification", "controle_vanguard.csv"), index=False)
    ok = d.dropna()
    par_mois = ok.groupby("mois").apply(lambda x: pd.Series({
        "corr": np.corrcoef(x["poids_vanguard"], x["poids_panneau"])[0, 1],
        "ecart_total": 0.5 * np.abs(x["poids_vanguard"] / x["poids_vanguard"].sum()
                                    - x["poids_panneau"] / x["poids_panneau"].sum()).sum()}), include_groups=False)
    print("\nPar mois (corrélation des poids ; écart total = ½ Σ |écart| après normalisation) :")
    print(par_mois.round(4).to_string())
    der = ok[ok["mois"] == ok["mois"].max()].copy()
    der["ecart"] = der["poids_panneau"] / der["poids_panneau"].sum() - der["poids_vanguard"] / der["poids_vanguard"].sum()
    print("\nPlus gros écarts au dernier mois (points de %) :")
    print((der.reindex(der["ecart"].abs().sort_values(ascending=False).index).head(15)
           .assign(poids_vanguard=lambda x: 100 * x["poids_vanguard"], poids_panneau=lambda x: 100 * x["poids_panneau"],
                   ecart=lambda x: 100 * x["ecart"])).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
