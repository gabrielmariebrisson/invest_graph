"""Thèmes JKP (Jensen, Kelly & Pedersen 2023), États-Unis : 13 grappes de facteurs, rendements quotidiens pondérés
par la capitalisation plafonnée (ret_vw_cap) → rendements mensuels composés (DEC-88, BASES_MANQUANTES §2.2).
Entrée : archive_v2/donnees/jkp_brut/clusters_all_daily.csv (1926 → 2024-12). Sortie :
donnees/derive/jkp_themes_mensuels.parquet (mois × grappe). Un rendement du mois m est connu à la fin de m."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402


def main():
    f = chemin("archive_v2", "donnees", "jkp_brut", "clusters_all_daily.csv")
    morceaux = []
    for d in pd.read_csv(f, usecols=["excntry", "cluster", "date", "ret_vw_cap"], chunksize=2_000_000):
        morceaux.append(d[d["excntry"] == "USA"])
    d = pd.concat(morceaux)
    d["mois"] = pd.to_datetime(d["date"]).dt.to_period("M")
    m = d.groupby(["mois", "cluster"])["ret_vw_cap"].apply(lambda r: float(np.prod(1 + r) - 1)).unstack()
    m.index = m.index.astype(str)
    m.to_parquet(chemin("donnees", "derive", "jkp_themes_mensuels.parquet"))
    print("%d mois (%s → %s), grappes : %s" % (len(m), m.index[0], m.index[-1], list(m.columns)))


if __name__ == "__main__":
    main()
