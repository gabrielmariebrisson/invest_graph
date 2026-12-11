"""Rendements mensuels des marchés régionaux en dollars (DEC-90, nœuds région) à partir des marchés de JKP par pays
(archive_v2/donnees/jkp_brut/market_returns_daily.csv, mkt_vw en USD, capitalisation de la veille me_lag1).
Région = moyenne des pays pondérée par la capitalisation du début de mois. Sortie :
donnees/derive/marches_regions_mensuels.parquet (mois × région), jusqu'en 2024-12."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

REGIONS = {
    "usa": ["USA"],
    "europe": ["GBR", "DEU", "FRA", "CHE", "NLD", "ITA", "ESP", "SWE", "DNK", "BEL", "FIN", "NOR", "IRL", "AUT", "PRT",
               "POL", "GRC", "CZE", "HUN", "LUX", "TUR", "RUS", "ISR", "ZAF"],                   # comme « EMEA »
    "asie": ["JPN", "CHN", "HKG", "TWN", "KOR", "IND", "AUS", "SGP", "MYS", "THA", "IDN", "PHL", "NZL", "VNM", "PAK"],
    "ameriques_hors_usa": ["CAN", "MEX", "BRA", "CHL", "COL", "PER", "ARG"],
}


def main():
    d = pd.read_csv(chemin("archive_v2", "donnees", "jkp_brut", "market_returns_daily.csv"),
                    usecols=["excntry", "date", "me_lag1", "mkt_vw"])
    d["mois"] = pd.to_datetime(d["date"]).dt.to_period("M")
    r = d.groupby(["excntry", "mois"]).agg(ret=("mkt_vw", lambda x: float(np.prod(1 + x) - 1)),
                                             me=("me_lag1", "first")).reset_index()
    out = {}
    for reg, pays in REGIONS.items():
        x = r[r["excntry"].isin(pays)].dropna(subset=["ret", "me"])
        out[reg] = x.groupby("mois").apply(lambda g: float(np.average(g["ret"], weights=g["me"])))
    m = pd.DataFrame(out).sort_index()
    m.index = m.index.astype(str)
    m.to_parquet(chemin("donnees", "derive", "marches_regions_mensuels.parquet"))
    print(m.loc["2008-09":"2008-11"].round(3).to_string())
    print("%d mois (%s → %s)" % (len(m), m.index[0], m.index[-1]))


if __name__ == "__main__":
    main()
