"""CFTC Commitments of Traders (legacy, contrats à terme seuls, donnees/brut/cftc/deacot<année>.zip) → positionnement
net des spéculateurs (non-commerciaux) sur 5 marchés, pour les nœuds facteurs (comparaison Bloomberg/OpenBB, 08/12/2026).
Mesure : (non-commerciaux longs − courts) / open interest. Datation : rapport du MARDI publié le vendredi → disponible
au mardi + 7 jours (prudent : un lundi férié repousse la publication au lundi suivant ; relecture du 09/12/2026). Sortie : donnees/derive/cftc_positions.parquet (marche, date_rapport, publication, net)
"""
import glob
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

MARCHES = {"13874A": "sp500", "043602": "ust10", "067651": "wti", "088691": "or", "098662": "usd"}
SORTIE = chemin("donnees", "derive", "cftc_positions.parquet")


def main():
    morceaux = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "cftc", "deacot*.zip"))):
        with zipfile.ZipFile(f) as z:
            d = pd.read_csv(z.open(z.namelist()[0]), dtype=str, skipinitialspace=True)
        d.columns = [c.strip() for c in d.columns]
        d["code"] = d["CFTC Contract Market Code"].str.strip()
        d = d[d["code"].isin(MARCHES)]
        if d.empty:
            continue
        num = {k: pd.to_numeric(d[k].str.replace(",", "").str.strip(), errors="coerce")
               for k in ("Open Interest (All)", "Noncommercial Positions-Long (All)",
                         "Noncommercial Positions-Short (All)")}
        date = pd.to_datetime(d["As of Date in Form YYYY-MM-DD"].str.strip(), errors="coerce")
        morceaux.append(pd.DataFrame({
            "marche": d["code"].map(MARCHES).values, "date_rapport": date.values,
            "publication": (date + pd.Timedelta(days=7)).values,
            "net": ((num["Noncommercial Positions-Long (All)"] - num["Noncommercial Positions-Short (All)"])
                    / num["Open Interest (All)"]).values}))
    out = pd.concat(morceaux, ignore_index=True).dropna().drop_duplicates(["marche", "date_rapport"])
    out = out.sort_values(["marche", "date_rapport"])
    out.to_parquet(SORTIE, index=False)
    print(out.groupby("marche")["date_rapport"].agg(["min", "max", "size"]).to_string())


if __name__ == "__main__":
    main()
