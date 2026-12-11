"""SEC fails-to-deliver (donnees/brut/sec_ftd/cnsfails*.zip, bimensuels, 2009-07 →) → défauts de livraison quotidiens
en dollars des titres du panneau (comparaison Bloomberg/OpenBB, 08/12/2026). Une ligne n'apparaît que si le solde de
défauts dépasse le seuil de publication de la SEC : absence = pas de défaut notable. Datation à l'intégration :
règlement + 30 jours (publication en fin de quinzaine suivante).
Sortie : donnees/derive/ftd_quotidien.parquet (date, ticker, valeur_usd)
"""
import glob
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

SORTIE = chemin("donnees", "derive", "ftd_quotidien.parquet")


def main():
    ce = pd.read_csv(chemin("donnees", "derive", "cusip_entites.csv"), dtype=str)
    tick = dict(zip(ce["cusip8"], ce["ticker"]))
    morceaux = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "sec_ftd", "cnsfails*.zip"))):
        try:
            with zipfile.ZipFile(f) as z:
                d = pd.read_csv(z.open(z.namelist()[0]), sep="|", dtype=str, encoding="latin-1",
                                on_bad_lines="skip")
        except (zipfile.BadZipFile, ValueError) as e:
            print("  %s illisible : %s" % (os.path.basename(f), e), flush=True)
            continue
        d.columns = [c.strip().upper() for c in d.columns]
        d["cusip8"] = d["CUSIP"].astype(str).str.strip().str[:8]
        d = d[d["cusip8"].isin(tick)]
        if d.empty:
            continue
        q = pd.to_numeric(d["QUANTITY (FAILS)"], errors="coerce")
        p = pd.to_numeric(d["PRICE"], errors="coerce")
        morceaux.append(pd.DataFrame({"date": pd.to_datetime(d["SETTLEMENT DATE"], format="%Y%m%d", errors="coerce"),
                                      "ticker": d["cusip8"].map(tick), "valeur_usd": q * p}))
    out = pd.concat(morceaux, ignore_index=True).dropna()
    out = out.groupby(["date", "ticker"], as_index=False)["valeur_usd"].sum().sort_values(["ticker", "date"])
    out.to_parquet(SORTIE, index=False)
    print("%d lignes, %d titres, %s → %s" % (len(out), out["ticker"].nunique(), out["date"].min().date(),
                                            out["date"].max().date()))


if __name__ == "__main__":
    main()
