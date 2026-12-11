"""BLS QCEW → séries NATIONALES du secteur privé par secteur NAICS (plan/09 §6, canal main-d'œuvre ; 08/12/2026).

Lit donnees/brut/qcew/<année>_annual_singlefile.zip en flux (morceaux de 500 000 lignes, colonnes utiles seulement) et
garde area_fips = US000 (national), own_code = 5 (privé), agglvl_code 14 (secteur NAICS à 2 chiffres : « 31-33 »,
« 44-45 »…) et 15 (sous-secteur à 3 chiffres : « 311 »…).
Sortie : donnees/derive/qcew_secteurs.parquet (annee, naics, niveau, emploi, salaire_moyen, publication)
publication = 1er décembre de l'année suivante (le BLS publie l'année N vers septembre N+1 ; marge de deux mois).
L'archive est la version RÉVISÉE : légère fuite de révision, sans effet sur les croissances annuelles d'un secteur.
Usage : python scripts/extraire_qcew.py [debut fin]
"""
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

COLS = ["area_fips", "own_code", "industry_code", "agglvl_code", "annual_avg_emplvl", "avg_annual_pay"]
SORTIE = chemin("donnees", "derive", "qcew_secteurs.parquet")


def annee(a):
    f = chemin("donnees", "brut", "qcew", "%d_annual_singlefile.zip" % a)
    if not os.path.exists(f):
        return None
    morceaux = []
    with zipfile.ZipFile(f) as z:
        for c in pd.read_csv(z.open(z.namelist()[0]), dtype=str, usecols=COLS, chunksize=500_000):
            morceaux.append(c[(c["area_fips"] == "US000") & (c["own_code"] == "5")
                              & c["agglvl_code"].isin(["14", "15"])])
    d = pd.concat(morceaux)
    return pd.DataFrame({"annee": a, "naics": d["industry_code"].str.strip(),
                         "niveau": d["agglvl_code"].map({"14": 2, "15": 3}),
                         "emploi": pd.to_numeric(d["annual_avg_emplvl"], errors="coerce"),
                         "salaire_moyen": pd.to_numeric(d["avg_annual_pay"], errors="coerce"),
                         "publication": pd.Timestamp(a + 1, 12, 1)})


def main(debut=1999, fin=2025):
    sorties = []
    for a in range(debut, fin + 1):
        d = annee(a)
        if d is None:
            print("%d : fichier absent" % a, flush=True)
            continue
        print("%d : %d secteurs" % (a, len(d)), flush=True)
        sorties.append(d)
    out = pd.concat(sorties, ignore_index=True)
    out.to_parquet(SORTIE, index=False)
    print("écrit : %s (%d lignes)" % (SORTIE, len(out)))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
