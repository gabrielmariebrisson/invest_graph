"""Diagnostic cas par cas des positions 13F aberrantes (aucune correction automatique).

Signaux :
  A  un seul gérant détient > 15 % du capital (part = actions × cours brut / capitalisation de l'entreprise) ;
  B  la somme des positions 13F d'un titre dépasse 100 % du capital ce trimestre ;
  C  saut isolé : la position est > 10 fois la médiane des trimestres voisins du même gérant sur le même titre
     (et pèse > 2 % du capital).
Pour chaque cas des jeux SEC (2013+), on relit la ligne d'origine (VALUE, SSHPRNAMT, nom de l'émetteur, CUSIP) et on
compare le cours implicite VALUE / SSHPRNAMT au cours de marché : écart ≈ ×1000 → unités ; ≈ 1 → le gérant a bien
déclaré ce nombre d'actions (erreur de saisie ou position réelle à vérifier).

Sorties : resultats/verification/diagnostic_13f.csv (une ligne par position signalée),
          resultats/verification/diagnostic_13f_gerants.csv (synthèse par gérant).
"""
import glob
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402
from ig.donnees import prix, treize_f  # noqa: E402

SEUIL_A, SEUIL_C = 0.15, 10.0


def cours_bruts(tickers, dates):
    """Cours brut (non ajusté) à chaque date : clôture ajustée des splits × splits postérieurs (Yahoo)."""
    cfg = charger_config()
    a = prix.charger_actions(chemin(cfg["donnees"]["prix"]))
    a = a[a["ticker"].isin(set(tickers))]
    out = {}
    for t, g in a.groupby("ticker"):
        g = g.sort_values("date")
        d = pd.to_datetime(g["date"]).values
        cs = g["cs"].values
        spl = np.nan_to_num(g["split"].values, nan=1.0)
        spl[spl == 0] = 1.0
        apres = np.cumprod(spl[::-1])[::-1]                  # produit des splits à partir de chaque jour inclus
        apres = np.append(apres[1:], 1.0)                    # strictement après
        for dt in dates:
            k = np.searchsorted(d, np.datetime64(dt), side="right") - 1
            if k >= 0 and (np.datetime64(dt) - d[k]) < np.timedelta64(7, "D"):
                out[(t, dt)] = cs[k] * apres[k]
    return out


def noms_gerants():
    n = pd.read_csv(chemin(*treize_f.BCS, "cikmap.tab"), sep=None, engine="python")
    d = dict(zip(n["cik"], n["cikname"]))
    for f in sorted(glob.glob(chemin(*treize_f.SEC13F, "*_form13f.zip"))):
        s = treize_f._soumissions(zipfile.ZipFile(f))
        d.update(dict(zip(s["CIK"].astype(int), s["FILINGMANAGER_NAME"])))
    return d


def lignes_sec(cas):
    """Lignes d'origine des jeux SEC pour les cas (gerant, rdate) signalés."""
    voulus = {(int(g), pd.Timestamp(r)) for g, r in zip(cas["gerant"], cas["rdate"])}
    t = pd.read_csv(chemin("donnees", "derive", "cusip_entites.csv"))
    c2t = dict(zip(t["cusip8"], t["ticker"]))
    out = []
    for f in sorted(glob.glob(chemin(*treize_f.SEC13F, "*_form13f.zip"))):
        z = zipfile.ZipFile(f)
        s = treize_f._soumissions(z)
        s["CIK"] = s["CIK"].astype(int)
        s = s[[(c, r) in voulus for c, r in zip(s["CIK"], s["rdate"])]]
        if s.empty:
            continue
        d = pd.read_csv(treize_f._ouvrir(z, "INFOTABLE.tsv"), sep="\t", dtype=str, on_bad_lines="skip",
                        usecols=["ACCESSION_NUMBER", "NAMEOFISSUER", "TITLEOFCLASS", "CUSIP", "VALUE", "SSHPRNAMT",
                                 "SSHPRNAMTTYPE", "PUTCALL", "OTHERMANAGER"])
        d = d[d["ACCESSION_NUMBER"].isin(set(s["ACCESSION_NUMBER"]))]
        d["ticker"] = d["CUSIP"].str.upper().str[:8].map(c2t)
        d = d.merge(s[["ACCESSION_NUMBER", "CIK", "rdate", "fdate", "SUBMISSIONTYPE", "AMENDMENTTYPE"]],
                    on="ACCESSION_NUMBER")
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    p = np.load(chemin("donnees", "derive", "panneau.npz"))
    m = json.load(open(chemin("donnees", "derive", "panneau_meta.json")))
    a_de = {x: i for i, x in enumerate(m["mois"])}
    t_de = {x: i for i, x in enumerate(m["tickers"])}
    pos = pd.read_parquet(chemin("donnees", "derive", "positions_13f.parquet"))
    pos["a"] = pos["rdate"].dt.strftime("%Y-%m").map(a_de)
    pos["i"] = pos["ticker"].map(t_de)
    pos = pos.dropna(subset=["a", "i"])
    pos[["a", "i"]] = pos[["a", "i"]].astype(int)
    cap = p["cap_firme"]
    pos["cap"] = cap[pos["a"].values, pos["i"].values]
    dates = sorted(pos["rdate"].unique())
    cb = cours_bruts(pos["ticker"].unique(), dates)
    pos["cours"] = [cb.get((t, d), np.nan) for t, d in zip(pos["ticker"], pos["rdate"])]
    pos["part"] = pos["actions"] * pos["cours"] / pos["cap"]
    pos["source"] = np.where(pos["rdate"] <= pd.Timestamp(str(treize_f.FIN_BCS)), "BCS", "SEC")
    # C : saut par rapport aux trimestres voisins du même gérant sur le même titre
    pos = pos.sort_values(["gerant", "ticker", "rdate"])
    g = pos.groupby(["gerant", "ticker"])["actions"]
    voisins = pd.concat([g.shift(1), g.shift(-1)], axis=1).median(axis=1)
    pos["saut"] = pos["actions"] / voisins
    tot = pos.groupby(["ticker", "rdate"])["part"].transform("sum")
    pos["total_titre"] = tot
    A = pos["part"] > SEUIL_A
    B = (pos["total_titre"] > 1.0) & (pos["part"] > 0.02)      # contributeurs notables d'un titre à > 100 %
    C = (pos["saut"] > SEUIL_C) & (pos["part"] > 0.02)
    cas = pos[A | B | C].copy()
    cas["signal"] = np.where(A[A | B | C], "A", "") + np.where(B[A | B | C], "B", "") + np.where(C[A | B | C], "C", "")
    noms = noms_gerants()
    cas["nom_gerant"] = cas["gerant"].map(noms)
    print("positions évaluables : %d ; titres-trimestres > 100 %% : %d ; positions signalées : %d (A %d, B %d, C %d)" % (
        pos["part"].notna().sum(), pos.loc[pos["total_titre"] > 1, ["ticker", "rdate"]].drop_duplicates().shape[0],
        len(cas), A.sum(), B.sum(), C.sum()))
    # lignes d'origine pour le SEC
    sec = cas[cas["source"] == "SEC"]
    if len(sec):
        brut = lignes_sec(sec)
        if len(brut):
            brut["VALUE"] = pd.to_numeric(brut["VALUE"], errors="coerce")
            brut["SSHPRNAMT"] = pd.to_numeric(brut["SSHPRNAMT"], errors="coerce")
            # VALUE en milliers de dollars jusqu'aux rapports de fin 2022 (règle SEC), en dollars ensuite
            mult = np.where(brut["rdate"] < pd.Timestamp("2022-12-31"), 1000.0, 1.0)
            brut["cours_implicite"] = brut["VALUE"] * mult / brut["SSHPRNAMT"]
            agg = (brut.dropna(subset=["ticker"]).groupby(["CIK", "ticker", "rdate"])
                   .agg(lignes=("SSHPRNAMT", "size"), accessions=("ACCESSION_NUMBER", "nunique"),
                        types=("SUBMISSIONTYPE", lambda x: ",".join(sorted(set(x)))),
                        emetteur=("NAMEOFISSUER", "first"), cusip=("CUSIP", "first"),
                        cours_implicite=("cours_implicite", "median"), autres_gerants=("OTHERMANAGER", "nunique"))
                   .reset_index().rename(columns={"CIK": "gerant"}))
            cas = cas.merge(agg, on=["gerant", "ticker", "rdate"], how="left")
            cas["ratio_cours"] = cas["cours_implicite"] / cas["cours"]
    cols = [c for c in ["signal", "source", "gerant", "nom_gerant", "ticker", "rdate", "fdate", "actions", "cours", "part",
                        "total_titre", "saut", "lignes", "accessions", "types", "autres_gerants", "emetteur", "cusip",
                        "cours_implicite", "ratio_cours"] if c in cas.columns]
    cas = cas[cols].sort_values(["gerant", "rdate", "ticker"])
    os.makedirs(chemin("resultats", "verification"), exist_ok=True)
    cas.to_csv(chemin("resultats", "verification", "diagnostic_13f.csv"), index=False)
    sg = (cas.groupby(["gerant", "nom_gerant"], dropna=False)
          .agg(cas=("ticker", "size"), titres=("ticker", "nunique"), trimestres=("rdate", "nunique"),
               premier=("rdate", "min"), dernier=("rdate", "max"), part_max=("part", "max"),
               signaux=("signal", lambda x: ",".join(sorted(set(x)))))
          .reset_index().sort_values("cas", ascending=False))
    nb_pos = pos.groupby("gerant").size()
    sg["positions_du_gerant"] = sg["gerant"].map(nb_pos)
    sg.to_csv(chemin("resultats", "verification", "diagnostic_13f_gerants.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 45)
    print(sg.head(40).to_string(index=False))


if __name__ == "__main__":
    main()
