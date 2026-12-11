"""Chiffre d'affaires par zone géographique (axe Geographical des Notes SEC), membres du panneau, faits annuels
(qtrs = 4) des 10-K. Sortie : donnees/derive/notes_geo.parquet (adsh, cik, accepted, ddate, tag, membre, value).
Sert à l'attribut « part du chiffre d'affaires hors des États-Unis » (canal devises et régions, plan/09 §6)."""
import glob
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from extraire_notes_liens import axes_de, ciks_membres, ouvrir  # noqa: E402

TAGS = {"Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense",
        "SalesRevenueServicesNet"}


def un_fichier(f, ciks):
    z = zipfile.ZipFile(f)
    sub = pd.read_csv(ouvrir(z, "sub.tsv"), sep="\t", dtype=str, usecols=["adsh", "cik", "form", "accepted"])
    sub = sub[sub["cik"].astype(int).isin(ciks) & sub["form"].isin(["10-K", "10-K/A", "10-KT"])]
    if sub.empty:
        return pd.DataFrame()
    dim = pd.read_csv(ouvrir(z, "dim.tsv"), sep="\t", dtype=str, on_bad_lines="skip")
    dim["ax"] = dim["segments"].map(axes_de)
    # une seule dimension, géographique : chiffre d'affaires d'une zone, sans autre découpage
    dim = dim[dim["ax"].map(lambda l: len(l) == 1 and l[0][0] == "Geographical")]
    memb = dict(zip(dim["dimhash"], dim["ax"].map(lambda l: l[0][1])))
    ad = set(sub["adsh"])
    out = []
    for ch in pd.read_csv(ouvrir(z, "num.tsv"), sep="\t", dtype=str, chunksize=2_000_000, on_bad_lines="skip",
                          usecols=["adsh", "tag", "ddate", "qtrs", "uom", "dimh", "value"]):
        ch = ch[ch["adsh"].isin(ad) & ch["dimh"].isin(memb.keys()) & ch["tag"].isin(TAGS) & (ch["qtrs"] == "4")
                & (ch["uom"] == "USD")]
        if len(ch):
            out.append(ch)
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d["membre"] = d["dimh"].map(memb)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    return d.merge(sub, on="adsh")[["adsh", "cik", "accepted", "ddate", "tag", "membre", "value"]]


def main():
    ciks = ciks_membres()
    parts = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "sec_notes", "*.zip"))):
        d = un_fichier(f, ciks)
        print("  %s : %d faits" % (os.path.basename(f), len(d)), flush=True)
        if len(d):
            parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(chemin("donnees", "derive", "notes_geo.parquet"), index=False)
    print("total : %d faits, %d dépôts, membres les plus fréquents : %s" % (
        len(d), d["adsh"].nunique(), d["membre"].value_counts().head(15).to_dict()), flush=True)


if __name__ == "__main__":
    main()
