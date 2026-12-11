"""BLS PPI par industrie (série PC, téléchargée le 08/12/2026) → indices mensuels des industries NAICS à 3 chiffres.

Séries « industrie » = code industrie égal au code produit (PCU311---311---), non désaisonnalisées. Le fichier ne garde
que la DERNIÈRE valeur (révisions jusqu'à 4 mois après publication) : en_main.ppi applique un retard de 4 mois.
Sortie : donnees/derive/ppi_industries.parquet (naics3, mois « AAAA-MM », indice)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

D = chemin("donnees", "brut", "bls_ppi")
SORTIE = chemin("donnees", "derive", "ppi_industries.parquet")


def main():
    s = pd.read_csv(os.path.join(D, "pc.series"), sep="\t", dtype=str)
    s.columns = [c.strip() for c in s.columns]
    s = s.apply(lambda c: c.str.strip())
    s["naics"] = s["industry_code"].str.replace("-", "", regex=False)
    s = s[(s["industry_code"] == s["product_code"]) & (s["naics"].str.len() == 3) & (s["seasonal"] == "U")]
    ids = dict(zip(s["series_id"], s["naics"]))
    d = pd.read_csv(os.path.join(D, "pc.data.0.Current"), sep="\t", dtype=str)
    d.columns = [c.strip() for c in d.columns]
    d["series_id"] = d["series_id"].str.strip()
    d = d[d["series_id"].isin(ids) & d["period"].str.strip().str.match(r"M(0[1-9]|1[0-2])$")]
    d["naics3"] = d["series_id"].map(ids)
    d["mois"] = d["year"].str.strip() + "-" + d["period"].str.strip().str[1:]
    d["indice"] = pd.to_numeric(d["value"], errors="coerce")
    out = d.dropna(subset=["indice"])[["naics3", "mois", "indice"]].sort_values(["naics3", "mois"])
    out.to_parquet(SORTIE, index=False)
    print("%d industries, %d lignes, %s → %s" % (out["naics3"].nunique(), len(out), out["mois"].min(), out["mois"].max()))


if __name__ == "__main__":
    main()
