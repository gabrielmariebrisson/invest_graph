"""Extraction des liens NOMMÉS entre entreprises dans les Notes SEC (donnees/brut/sec_notes, 2009 → 2026).

Pour chaque dépôt 10-K / 10-Q d'un membre (CIK du panneau, prédécesseurs compris), on garde les faits chiffrés
(num.tsv) dont une dimension porte un axe de lien :
  MajorCustomers, ConcentrationRiskByType, ConcentrationRiskByBenchmark  → fournisseur → client (part des ventes)
  LineOfCreditFacility, CreditFacility, DebtInstrument, LongtermDebtType  → entreprise → banque / dette
  CounterpartyName, LongTermContractsOrProgramsByCustomer                 → contrats, contreparties
  RelatedPartyTransactionsByRelatedParty                                   → parties liées
  ScheduleOfEquityMethodInvestmentEquityMethodInvesteeName                 → participations, coentreprises
avec la date d'acceptation du dépôt (point-in-time). Aucun rapprochement de noms ici (étape suivante).

Sortie : donnees/derive/notes_liens.parquet (un fait par ligne : adsh, cik, accepted, form, fy, fp, tag, ddate,
qtrs, uom, value, segments complets, axe, membre).
"""
import glob
import json
import os
import sys
import zipfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402
from ig.donnees import predecesseurs  # noqa: E402

AXES = {"MajorCustomers", "ConcentrationRiskByType", "ConcentrationRiskByBenchmark", "LineOfCreditFacility",
        "CreditFacility", "DebtInstrument", "LongtermDebtType", "CounterpartyName",
        "LongTermContractsOrProgramsByCustomer", "RelatedPartyTransactionsByRelatedParty",
        "ScheduleOfEquityMethodInvestmentEquityMethodInvesteeName"}
AXES_NOMMES = {"MajorCustomers", "LineOfCreditFacility", "CounterpartyName", "LongTermContractsOrProgramsByCustomer",
               "RelatedPartyTransactionsByRelatedParty", "ScheduleOfEquityMethodInvestmentEquityMethodInvesteeName"}


def ciks_membres():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    c = set(u["cik"].dropna().astype(int)) | set(s["cik"].dropna().astype(int)) | set(predecesseurs.anciens())
    return c


def ouvrir(z, nom):
    for n in z.namelist():
        if n == nom or n.endswith("/" + nom):
            return z.open(n)
    raise KeyError(nom)


def axes_de(seg):
    out = []
    for part in str(seg).strip(";").split(";"):
        if "=" in part:
            a, m = part.split("=", 1)
            out.append((a.split(":")[-1], m))
    return out


def un_trimestre(f, ciks):
    z = zipfile.ZipFile(f)
    sub = pd.read_csv(ouvrir(z, "sub.tsv"), sep="\t", dtype=str,
                      usecols=["adsh", "cik", "form", "fy", "fp", "period", "accepted"])
    sub = sub[sub["cik"].astype(int).isin(ciks) & sub["form"].isin(["10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT"])]
    if sub.empty:
        return pd.DataFrame()
    dim = pd.read_csv(ouvrir(z, "dim.tsv"), sep="\t", dtype=str, on_bad_lines="skip")
    dim["axes"] = dim["segments"].map(axes_de)
    dim = dim[dim["axes"].map(lambda l: any(a in AXES for a, _ in l))]
    garde = set(dim["dimhash"])
    seg = dict(zip(dim["dimhash"], dim["segments"]))
    ad = set(sub["adsh"])
    morceaux = []
    for ch in pd.read_csv(ouvrir(z, "num.tsv"), sep="\t", dtype=str, chunksize=2_000_000, on_bad_lines="skip",
                          usecols=["adsh", "tag", "version", "ddate", "qtrs", "uom", "dimh", "value"]):
        ch = ch[ch["adsh"].isin(ad) & ch["dimh"].isin(garde)]
        if len(ch):
            morceaux.append(ch)
    if not morceaux:
        return pd.DataFrame()
    n = pd.concat(morceaux, ignore_index=True)
    n["segments"] = n["dimh"].map(seg)
    lignes = []
    for r in n.itertuples(index=False):
        for a, m in axes_de(r.segments):
            if a in AXES:
                lignes.append((r.adsh, r.tag, r.ddate, r.qtrs, r.uom, r.value, r.segments, a, m))
    d = pd.DataFrame(lignes, columns=["adsh", "tag", "ddate", "qtrs", "uom", "value", "segments", "axe", "membre"])
    d = d.merge(sub, on="adsh")
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["fichier"] = os.path.basename(f)
    return d


def main():
    ciks = ciks_membres()
    fichiers = sorted(glob.glob(chemin("donnees", "brut", "sec_notes", "*.zip")))
    dest = chemin("donnees", "derive", "notes_liens")
    os.makedirs(dest, exist_ok=True)
    for f in fichiers:
        out = os.path.join(dest, os.path.basename(f).replace(".zip", ".parquet"))
        if os.path.exists(out):
            continue
        try:
            d = un_trimestre(f, ciks)
        except Exception as e:  # une archive abîmée ne doit pas arrêter les autres
            print("  ERREUR", os.path.basename(f), repr(e)[:200], flush=True)
            continue
        d.to_parquet(out, index=False)
        nom = d[d["axe"].isin(AXES_NOMMES)] if len(d) else d
        print("  %s : %d faits, %d dépôts, %d membres nommés distincts" % (
            os.path.basename(f), len(d), d["adsh"].nunique() if len(d) else 0,
            nom["membre"].nunique() if len(nom) else 0), flush=True)
    tout = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(dest, "*.parquet")))], ignore_index=True)
    tout.to_parquet(chemin("donnees", "derive", "notes_liens.parquet"), index=False)
    print("total : %d faits, %d dépôts, axes %s" % (len(tout), tout["adsh"].nunique(),
                                                     json.dumps(tout["axe"].value_counts().to_dict())), flush=True)


if __name__ == "__main__":
    main()
