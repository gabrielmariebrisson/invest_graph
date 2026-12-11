"""Résumé des gérants passifs déduits des 13F (calculés dans la construction du panneau, étape 13F, DEC-75).

Part active (Cremers & Petajisto 2009) = ½ Σ_i |w_gérant,i − w_indice,i| sur les membres du S&P 500 du mois du
portefeuille ; passif si au moins `min_titres` membres et part active < `part_active_max` (config.yaml).
Lit donnees/derive/gerants_passifs.csv et affiche, par année, le nombre de gérants passifs et les plus gros.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402


def main():
    d = pd.read_csv(chemin("donnees", "derive", "gerants_passifs.csv"), parse_dates=["rdate"])
    q = d.groupby(d["rdate"].dt.year).agg(gerants=("gerant", "nunique"),
                                         passifs=("passif", lambda x: int(d.loc[x.index][x]["gerant"].nunique())))
    print(q.to_string())
    noms = pd.read_csv(chemin("donnees", "brut", "bcs_13f", "cikmap.tab"), sep=None, engine="python")
    nom = dict(zip(noms["cik"], noms["cikname"]))
    p = d[d["passif"]].groupby("gerant").agg(trimestres=("rdate", "size"), pa=("part_active", "median"),
                                             n=("n_titres", "median")).sort_values("trimestres", ascending=False)
    p["nom"] = p.index.map(lambda c: nom.get(c, ""))
    print(p.head(40).round(3).to_string())


if __name__ == "__main__":
    main()
