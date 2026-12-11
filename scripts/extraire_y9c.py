"""FR Y-9C (holdings bancaires) → donnees/derive/y9c_banques.parquet : un état par holding et par trimestre.

Rubriques (séries MDRM ; le préfixe change selon les années, la première présente est prise) :
  actifs           BHCK2170
  depots           BHDM6631 + BHDM6636 + BHFN6631 + BHFN6636 (non rémunérés et rémunérés, domestiques et étrangers)
  prets            BHCK2122 (prêts et crédits-bails, nets des intérêts non acquis)
  fonds_propres    BHCK3210 (fonds propres de la holding)
  tier1            BHCA7206 | BHCK7206 (ratio Tier 1, en %)
  pertes_latentes  (BHCK1773 − BHCK1772) + (BHCK1771 − BHCK1754) : juste valeur − coût amorti, titres AFS + HTM
Datation : fin de trimestre RSSD9999 ; visible 60 jours après (dépôt à ~40 jours, marge de prudence, DEC-82).
Fichiers : donnees/brut/y9c/bhcfAAMM.csv (Fed de Chicago, 2009 T1 → 2021 T1) et, s'il y en a, les fichiers FFIEC
déposés à la main par l'utilisateur dans le même dossier (tout CSV ou ZIP contenant RSSD9001 et RSSD9999).
"""
import csv
import glob
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

RUBRIQUES = ["BHCK2170", "BHDM6631", "BHDM6636", "BHFN6631", "BHFN6636", "BHCK2122", "BHCK3210", "BHCA7206",
             "BHCK7206", "BHCK1773", "BHCK1772", "BHCK1771", "BHCK1754"]


def _lire_un(f):
    """CSV de la Fed de Chicago (virgules) ou fichier FFIEC (^ ou tabulations, éventuellement dans un ZIP)."""
    if f.lower().endswith(".zip"):
        with zipfile.ZipFile(f) as z:
            noms = [n for n in z.namelist() if n.lower().endswith((".txt", ".csv"))]
            return pd.concat([_lire_tampon(z.read(n)) for n in noms], ignore_index=True)
    with open(f, "rb") as h:
        return _lire_tampon(h.read())


def _lire_tampon(b):
    tete = b[:4000].decode("latin-1")
    sep = "^" if "^" in tete.splitlines()[0] else ("\t" if "\t" in tete.splitlines()[0] else ",")
    # fichiers FFIEC : guillemets non fermés dans les libellés → guillemets lus comme des caractères ordinaires
    d = pd.read_csv(io.BytesIO(b), sep=sep, dtype=str, encoding="latin-1", low_memory=False,
                    quoting=csv.QUOTE_NONE if sep != "," else csv.QUOTE_MINIMAL)
    d.columns = [c.strip().upper() for c in d.columns]
    if "RSSD9001" not in d.columns:
        return pd.DataFrame()
    garde = [c for c in ["RSSD9001", "RSSD9017", "RSSD9999"] + RUBRIQUES if c in d.columns]
    d = d[garde]
    return d[pd.to_numeric(d["RSSD9001"], errors="coerce").notna()]   # retire la ligne de libellés FFIEC


def main():
    fichiers = sorted(glob.glob(chemin("donnees", "brut", "y9c", "*")))
    morceaux = [_lire_un(f) for f in fichiers if f.lower().endswith((".csv", ".zip", ".txt"))]
    d = pd.concat([m for m in morceaux if len(m)], ignore_index=True)
    for c in RUBRIQUES:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    out = pd.DataFrame({"rssd": pd.to_numeric(d["RSSD9001"]).astype(int), "nom": d["RSSD9017"].str.strip(),
                        "fin_trimestre": pd.to_datetime(d["RSSD9999"].str[:8], format="%Y%m%d", errors="coerce")})
    k = 1000.0                                                      # milliers de dollars → dollars
    out["actifs"] = d["BHCK2170"] * k
    out["depots"] = d[["BHDM6631", "BHDM6636", "BHFN6631", "BHFN6636"]].sum(1, min_count=1) * k
    out["prets"] = d["BHCK2122"] * k
    out["fonds_propres"] = d["BHCK3210"] * k
    out["tier1"] = d["BHCA7206"].fillna(d["BHCK7206"]) / 100
    afs = d["BHCK1773"] - d["BHCK1772"]
    htm = d["BHCK1771"] - d["BHCK1754"]
    out["pertes_latentes"] = afs.fillna(0).where(afs.notna() | htm.notna()) + htm.fillna(0)
    out["pertes_latentes"] *= k
    out = out.dropna(subset=["fin_trimestre", "actifs"]).drop_duplicates(["rssd", "fin_trimestre"], keep="last")
    out["visible"] = out["fin_trimestre"] + pd.Timedelta(days=60)
    out.to_parquet(chemin("donnees", "derive", "y9c_banques.parquet"), index=False)
    print("%d fichiers ; %d holdings ; %d trimestres (%s → %s)" % (
        len(fichiers), out["rssd"].nunique(), out["fin_trimestre"].nunique(), out["fin_trimestre"].min().date(),
        out["fin_trimestre"].max().date()), flush=True)


if __name__ == "__main__":
    main()
