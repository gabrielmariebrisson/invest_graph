"""Contrôle indépendant des cours : cours implicite des 13F (VALUE / SSHPRNAMT, médiane sur les gérants) par CUSIP et
trimestre, et cours CRSP de la base BCS (out_scrape.prc, par PERMNO) avant 2013. Un titre dont notre cours brut
s'écarte durablement du cours implicite est probablement rattaché à la mauvaise série (ticker réutilisé).
Sortie : donnees/derive/cours_13f.parquet (cusip8, rdate, cours_13f, n) et resultats/verification/controle_cours.csv"""
import glob
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ig import chemin  # noqa: E402
from ig.donnees import treize_f  # noqa: E402
from diagnostic_13f import cours_bruts  # noqa: E402


def cours_sec():
    """Cours implicite par CUSIP et trimestre. L'unité de VALUE varie selon les fichiers (milliers de $ jusqu'aux
    portefeuilles de juin 2018, dollars ensuite dans les jeux republiés) et parfois selon le déposant : on fixe
    l'unité DÉPÔT PAR DÉPÔT, celle qui rapproche ses lignes du consensus des autres gérants."""
    out = []
    for f in sorted(glob.glob(chemin(*treize_f.SEC13F, "*_form13f.zip"))):
        z = zipfile.ZipFile(f)
        s = treize_f._soumissions(z)
        # dépôts à temps seulement (≤ 120 jours après le portefeuille) : les dépôts tardifs ou modifiés d'anciens
        # trimestres ont souvent une autre unité et faussaient la médiane
        s = s[(s["SUBMISSIONTYPE"] == "13F-HR") & ((s["fdate"] - s["rdate"]).dt.days <= 120)]
        s = s[["ACCESSION_NUMBER", "rdate"]]
        d = pd.read_csv(treize_f._ouvrir(z, "INFOTABLE.tsv"), sep="\t", dtype=str, on_bad_lines="skip",
                        usecols=["ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
        d = d[d["PUTCALL"].isna() & d["SSHPRNAMTTYPE"].eq("SH")].merge(s, on="ACCESSION_NUMBER")
        v = pd.to_numeric(d["VALUE"], errors="coerce")
        n = pd.to_numeric(d["SSHPRNAMT"], errors="coerce")
        d["lp"] = np.log(v / n)                                   # log du cours si VALUE est en dollars
        d["cusip8"] = d["CUSIP"].str.upper().str[:8]
        d = d[np.isfinite(d["lp"])]
        defaut = np.where(d["rdate"] < pd.Timestamp("2022-12-31"), np.log(1000.0), 0.0)   # règle SEC (dollars depuis le 03/01/2023)
        cons = (d["lp"] + defaut).groupby([d["cusip8"], d["rdate"]]).transform("median")
        # par dépôt : écart médian au consensus avec chacune des deux unités
        e_d = (d["lp"] - cons).abs().groupby(d["ACCESSION_NUMBER"]).transform("median")
        e_k = (d["lp"] + np.log(1000.0) - cons).abs().groupby(d["ACCESSION_NUMBER"]).transform("median")
        d["px"] = np.exp(d["lp"] + np.where(e_k < e_d, np.log(1000.0), 0.0))
        out.append(d.groupby(["cusip8", "rdate"])["px"].agg(cours_13f="median", n="size").reset_index())
        print("  ", os.path.basename(f), flush=True)
    c = pd.concat(out).sort_values("n", ascending=False)       # un même trimestre peut figurer dans 2 fichiers :
    return c.drop_duplicates(["cusip8", "rdate"]).reset_index(drop=True)  # on garde celui qui a le plus de lignes


def main():
    c = cours_sec()
    o = pd.read_parquet(chemin(*treize_f.BCS, "out_scrape.parquet"), columns=["ncusip", "rdate", "prc"])
    o = o.drop_duplicates(["ncusip", "rdate"])
    o = pd.DataFrame({"cusip8": o["ncusip"], "rdate": pd.to_datetime(o["rdate"].astype(str)),
                      "cours_13f": o["prc"].abs(), "n": 1})
    c = pd.concat([o[o["rdate"] <= pd.Timestamp("2013-03-31")], c[c["rdate"] > pd.Timestamp("2013-03-31")]],
                  ignore_index=True)
    c.to_parquet(chemin("donnees", "derive", "cours_13f.parquet"), index=False)
    t = pd.read_csv(chemin("donnees", "derive", "cusip_entites.csv"))
    c = c.merge(t[["cusip8", "ticker"]], on="cusip8")
    m = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    p = np.load(chemin("donnees", "derive", "panneau.npz"))
    a_de = {x: i for i, x in enumerate(m["mois"])}
    t_de = {x: i for i, x in enumerate(m["tickers"])}
    c["a"] = c["rdate"].dt.strftime("%Y-%m").map(a_de)
    c = c.dropna(subset=["a"])
    c["a"] = c["a"].astype(int)
    c = c[[p["dispo"][a, t_de[x]] for a, x in zip(c["a"], c["ticker"])]]
    yahoo = [x for x in c["ticker"].unique() if not x.startswith("T:")]
    cb = cours_bruts(yahoo, sorted(c["rdate"].unique()))
    c["cours_nous"] = [cb.get((x, d), np.nan) for x, d in zip(c["ticker"], c["rdate"])]
    # plusieurs CUSIP par titre (anciennes émissions, autres classes) : on garde celui que détiennent le plus de
    # gérants ce trimestre (positions 13F), pas le premier venu
    pos = pd.read_parquet(chemin("donnees", "derive", "positions_13f.parquet"), columns=["ticker", "cusip8", "rdate"])
    nb = pos.groupby(["ticker", "cusip8", "rdate"]).size().rename("detenteurs").reset_index()
    c = c.merge(nb, on=["ticker", "cusip8", "rdate"], how="left").fillna({"detenteurs": 0})
    c = c.sort_values("detenteurs", ascending=False).drop_duplicates(["ticker", "rdate"])
    c["ratio"] = c["cours_nous"] / c["cours_13f"]
    c["ecart"] = np.abs(np.log(c["ratio"])) > np.log(1.2)
    r = (c.groupby("ticker").agg(trimestres=("rdate", "size"), en_ecart=("ecart", "sum"),
                                 ratio_median=("ratio", "median"), premier_ecart=("rdate", lambda x: x[c.loc[x.index, "ecart"]].min()),
                                 dernier_ecart=("rdate", lambda x: x[c.loc[x.index, "ecart"]].max()))
         .reset_index())
    r["part_ecart"] = r["en_ecart"] / r["trimestres"]
    r = r.sort_values("part_ecart", ascending=False)
    r.to_csv(chemin("resultats", "verification", "controle_cours.csv"), index=False)
    pd.set_option("display.width", 220)
    print("titres contrôlés :", len(r), "; avec écart > 20 % sur plus de 30 % des trimestres :", (r["part_ecart"] > 0.3).sum())
    print(r[r["en_ecart"] > 0].head(60).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
