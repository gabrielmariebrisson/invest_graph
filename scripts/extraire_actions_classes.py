"""Nombre d'actions PAR CLASSE des pages de garde (dei:EntityCommonStockSharesOutstanding avec la dimension de classe)
dans les Notes SEC (donnees/brut/sec_notes, 2009 → 2026). Les données agrégées « companyfacts » ne donnent pas la
classe : Tyson (A cotée, B familiale) n'y publie aucun nombre d'actions, Berkshire y mélange A et B.

Sortie : donnees/derive/actions_classes.parquet (adsh, cik, accepted, form, ddate, valeur, segments, classe)
— une ligne par (dépôt, classe) ; segments vide = total sans dimension.
"""
import glob
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from extraire_notes_liens import ciks_membres, ouvrir  # noqa: E402

TAGS = {"EntityCommonStockSharesOutstanding"}


def un_trimestre(f, ciks):
    z = zipfile.ZipFile(f)
    sub = pd.read_csv(ouvrir(z, "sub.tsv"), sep="\t", dtype=str, usecols=["adsh", "cik", "form", "accepted"])
    sub = sub[sub["cik"].astype(int).isin(ciks)]
    if sub.empty:
        return pd.DataFrame()
    ad = set(sub["adsh"])
    morceaux = []
    for ch in pd.read_csv(ouvrir(z, "num.tsv"), sep="\t", dtype=str, chunksize=2_000_000, on_bad_lines="skip",
                          usecols=["adsh", "tag", "ddate", "qtrs", "uom", "dimh", "value"]):
        ch = ch[ch["tag"].isin(TAGS) & ch["adsh"].isin(ad)]
        if len(ch):
            morceaux.append(ch)
    if not morceaux:
        return pd.DataFrame()
    n = pd.concat(morceaux, ignore_index=True)
    dim = pd.read_csv(ouvrir(z, "dim.tsv"), sep="\t", dtype=str, on_bad_lines="skip")
    n["segments"] = n["dimh"].map(dict(zip(dim["dimhash"], dim["segments"]))).fillna("")
    n = n.merge(sub, on="adsh")
    n["valeur"] = pd.to_numeric(n["value"], errors="coerce")
    n["classe"] = n["segments"].str.extract(r"ClassOfStock(?:Axis)?=([^;]+)")[0]
    return n[["adsh", "cik", "accepted", "form", "ddate", "valeur", "segments", "classe"]]


def main():
    ciks = ciks_membres()
    dest = chemin("donnees", "derive", "actions_classes")
    os.makedirs(dest, exist_ok=True)
    for f in sorted(glob.glob(chemin("donnees", "brut", "sec_notes", "*.zip"))):
        out = os.path.join(dest, os.path.basename(f).replace(".zip", ".parquet"))
        if os.path.exists(out):
            continue
        try:
            d = un_trimestre(f, ciks)
        except Exception as e:  # archive abîmée : on continue
            print("  ERREUR", os.path.basename(f), repr(e)[:150], flush=True)
            continue
        d.to_parquet(out, index=False)
        print("  %s : %d lignes, %d avec classe" % (os.path.basename(f), len(d),
                                                     d["classe"].notna().sum() if len(d) else 0), flush=True)
    tout = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(dest, "*.parquet")))],
                     ignore_index=True)
    tout.to_parquet(chemin("donnees", "derive", "actions_classes.parquet"), index=False)
    print("total : %d lignes, %d sociétés, %d avec classe" % (len(tout), tout["cik"].nunique(),
                                                              tout["classe"].notna().sum()), flush=True)


if __name__ == "__main__":
    main()
