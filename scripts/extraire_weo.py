"""Millésimes du World Economic Outlook (FMI) → prévisions telles que publiées (BASES_MANQUANTES §3.5, nœuds Région).

Entrée : donnees/brut/weo/weo{apr,sep,oct}AAAAall.xls (texte tabulé latin-1 ou UTF-16 selon le millésime, « Entire dataset by countries »), téléchargés
à la main par l'utilisateur (le site du FMI refuse les scripts ; l'API SDMX ne garde que les deux derniers millésimes).
Datation : un millésime d'avril (de septembre, d'octobre) n'est utilisé qu'à partir du 1er mai (1er octobre, 1er
novembre) : publication au milieu du mois, arrondie à la fin du mois. Chaque millésime garde ses propres valeurs (prévisions de l'époque,
jamais révisées après coup).
Sortie : donnees/derive/weo_millesimes.parquet (millesime, visible, iso, indicateur, annee, valeur).
Usage : python scripts/extraire_weo.py
"""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

INDICATEURS = {"NGDP_RPCH": "croissance_pib", "PCPIPCH": "inflation", "BCA_NGDPD": "solde_courant_pib",
               "GGXWDG_NGDP": "dette_publique_pib", "LUR": "chomage",
               "NGDPD": "pib_usd"}                                     # PIB en dollars : poids des pays dans une région


def lire(f):
    m = re.search(r"weo(apr|sep|oct)(\d{4})all\.xls$", os.path.basename(f), re.I)
    if not m:
        return None
    mois = {"apr": 4, "sep": 9, "oct": 10}[m.group(1).lower()]          # septembre : 2006, 2011
    an = int(m.group(2))
    tete = open(f, "rb").read(4)
    enc = "utf-16" if tete[:2] in (b"\xff\xfe", b"\xfe\xff") or tete[1:2] == b"\x00" else "latin-1"   # selon le millésime
    if enc == "utf-16" and tete[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        enc = "utf-16-le"
    d = pd.read_csv(f, sep="\t", encoding=enc, dtype=str, on_bad_lines="skip")
    d.columns = [str(c).strip() for c in d.columns]
    d = d[d["WEO Subject Code"].isin(INDICATEURS)]
    annees = [c for c in d.columns if re.fullmatch(r"\d{4}", str(c))]
    long = d.melt(id_vars=["ISO", "WEO Subject Code"], value_vars=annees, var_name="annee", value_name="valeur")
    long["valeur"] = pd.to_numeric(long["valeur"].str.replace(",", "").str.strip(), errors="coerce")
    long = long.dropna(subset=["valeur"])
    long["millesime"] = "%d-%02d" % (an, mois)
    long["visible"] = pd.Timestamp(an, mois + 1, 1)
    long["indicateur"] = long["WEO Subject Code"].map(INDICATEURS)
    long["annee"] = long["annee"].astype(int)
    return long.rename(columns={"ISO": "iso"})[["millesime", "visible", "iso", "indicateur", "annee", "valeur"]]


def main():
    parts = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "weo", "*all.xls"))):
        x = lire(f)
        if x is not None and len(x):
            parts.append(x)
            print("  %s : %d valeurs, %d pays" % (x["millesime"].iloc[0], len(x), x["iso"].nunique()), flush=True)
    d = pd.concat(parts, ignore_index=True)
    d.to_parquet(chemin("donnees", "derive", "weo_millesimes.parquet"), index=False)
    print("total : %d millésimes (%s → %s), %d valeurs" % (d["millesime"].nunique(), d["millesime"].min(),
                                                         d["millesime"].max(), len(d)))


if __name__ == "__main__":
    main()
