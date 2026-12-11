"""Construit donnees/brut/sp500/splits_corriges.csv à partir de resultats/verification/verification_splits.csv
(variation du nombre d'actions SEC autour de chaque « split » Yahoo de rapport non rond) et de décisions vérifiées
à la main (dépôts SEC, communiqués). split_vrai = variation réelle du nombre d'actions ; 1 = scission ou
distribution enregistrée par Yahoo comme un split (le cours baisse, mais aucune action n'est créée)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

# (ticker, date) → (split_vrai, cause, source)
MANUEL = {
    ("DD", "2019-06-03"): (1 / 3, "regroupement 1 pour 3 + scission de Corteva", "SEC : 2 246 M → 747 M actions"),
    ("ITT", "2011-11-01"): (0.5, "regroupement 1 pour 2 + scission d'Exelis et Xylem", "SEC : 185,5 M → 93,5 M"),
    ("LDOS", "2013-09-30"): (0.25, "regroupement 1 pour 4 + scission du nouveau SAIC", "SEC : 342,7 M → 86 M"),
    ("HON", "2026-06-29"): (0.5, "regroupement 1 pour 2 + scission d'Honeywell Aerospace",
                            "communiqué Honeywell (634 M → 317 M actions), SEC"),
    ("WTW", "2016-01-05"): (1 / 2.649, "regroupement 1 pour 2,649 après la fusion Willis–Towers Watson",
                            "10-Q WTW 2016 (sec.gov/Archives/edgar/data/0001140536/000114053616000058)"),
    ("AVB", "2026-08-14"): (1.0, "fusion dans Equity Residential (2,793 actions EQR par action AVB), pas un split",
                            "dépôts SEC AvalonBay août 2026"),
    ("RTX", "2020-04-03"): (1.0, "scission de Carrier et Otis ; la hausse du nombre d'actions vient de la fusion avec Raytheon",
                            "SEC : 866 M → 1 528 M actions (émission pour la fusion)"),
    ("OXY", "2014-12-01"): (1.0, "scission de California Resources", "SEC : actions quasi inchangées"),
    ("OXY", "2016-02-25"): (1.0, "distribution du reste de California Resources", "connaissance publique"),
    ("JEF", "2013-02-26"): (1.0, "scission de Crimson Wine (Leucadia) ; la hausse vient de la fusion avec Jefferies",
                            "SEC : 244,6 M → 363,9 M (émission pour la fusion)"),
    ("O", "2021-11-15"): (1.0, "scission d'Orion Office REIT ; la hausse vient de la fusion avec VEREIT",
                          "SEC : 404 M → 591 M (émission pour la fusion)"),
    ("JCI", "2016-09-06"): (0.955, "regroupement 0,955 des actions Tyco lors de la fusion avec Johnson Controls",
                            "termes de la fusion JCI–Tyco"),
    ("MTCH", "2020-07-01"): (2.1584, "séparation IAC / Match (2,1584 actions du nouveau Match par action IAC)",
                             "communiqué IAC–Match du 01/07/2020"),
    ("GOOG", "2015-04-27"): (1.0, "paiement d'ajustement aux porteurs de classe C, pas un split", "connaissance publique"),
    ("A", "2014-11-03"): (1.0, "scission de Keysight", "connaissance publique (la valeur SEC 608 M avant est une erreur)"),
    ("YUM", "2016-11-01"): (1.0, "scission de Yum China", "SEC 353,8 M après ; valeur avant erronée (unités)"),
    ("BRK-B", "2010-01-21"): (50.0, "vrai split 50 pour 1 des actions B", "connaissance publique"),
    ("GOOG", "2014-03-27"): (2.0, "dividende d'une action C par action (nombre total d'actions doublé)", "connaissance publique"),
    ("GOOGL", "2014-04-03"): (2.0, "dividende d'une action C par action (nombre total d'actions doublé)", "connaissance publique"),
    ("MAC", "2010-02-11"): (1.014, "dividende payé en actions", "SEC (hausse supplémentaire due à une émission)"),
}
DIVIDENDES_EN_ACTIONS_2008_2009 = {"MAC", "SPG", "FHN"}   # crise : dividendes payés en actions (vrais)
SCISSIONS_CONNUES = {  # pas de comptes SEC autour : scissions documentées publiquement
    "YUM": "Yum China (2016)", "XRX": "Conduent (2017)", "TNL": "Wyndham Hotels (2018)", "DXC": "CSRA (2015)",
    "GHC": "Cable One (2015)", "FBIN": "MasterBrand (2022)", "BFH": "Loyalty Ventures (2021)", "ECHO": "BSS (2019)",
    "UA": "ajustement classe C (2016)", "LEN": "Lennar classe B / Millrose", "NC": "Hyster-Yale / Hamilton Beach",
    "SSP": "Journal / scission", "VZ": "scission 2008"}


def main():
    v = pd.read_csv(chemin("resultats", "verification", "verification_splits.csv"))
    lignes = []
    for r in v.itertuples():
        cle = (r.ticker, str(r.date))
        if cle in MANUEL:
            sv, cause, src = MANUEL[cle]
        elif np.isfinite(r.variation_sec) and r.variation_sec > 0:
            proche_de_1 = abs(np.log(r.variation_sec)) < abs(np.log(r.variation_sec / r.split_yahoo))
            if proche_de_1 and abs(np.log(r.variation_sec)) < np.log(1.15):
                sv, cause = 1.0, "scission ou distribution enregistrée comme un split"
            elif abs(np.log(r.variation_sec / r.split_yahoo)) < np.log(1.15):
                sv, cause = r.split_yahoo, "vrai split ou dividende en actions"
            else:
                sv, cause = np.nan, "non tranché"
            src = "SEC : %.1f M → %.1f M actions" % (r.actions_avant_M, r.actions_apres_M)
        elif r.ticker in DIVIDENDES_EN_ACTIONS_2008_2009 and str(r.date) < "2010":
            sv, cause, src = r.split_yahoo, "vrai split ou dividende en actions", "dividende en actions (crise 2008-2009)"
        elif r.ticker in SCISSIONS_CONNUES:
            sv, cause, src = 1.0, "scission : " + SCISSIONS_CONNUES[r.ticker], "connaissance publique"
        else:
            # titres qui n'étaient pas membres à cette date (COMS, CPWR, MI, UPC, PARA = Banzai…) : sans effet
            sv, cause, src = r.split_yahoo, "non tranché, hors membres à cette date : rapport Yahoo conservé", ""
        lignes.append({"ticker": r.ticker, "date": r.date, "split_yahoo": r.split_yahoo, "split_vrai": sv,
                       "cause": cause, "source": src})
    d = pd.DataFrame(lignes)
    d.to_csv(chemin("donnees", "brut", "sp500", "splits_corriges.csv"), index=False)
    print(d["cause"].str.split(" :").str[0].value_counts().to_string())
    print(d[d["split_vrai"].isna()].to_string(index=False))


if __name__ == "__main__":
    main()
