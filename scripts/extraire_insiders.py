"""Formulaires 3, 4, 5 (SEC Insider Transactions Data Sets) → deux tables dérivées, émetteurs du panneau seulement.

1. donnees/derive/insiders_roles.parquet : (cik_emetteur, cik_personne, depot, administrateur, dirigeant)
   une ligne par dépôt et par déclarant ; rôles lus dans RPTOWNER_RELATIONSHIP (« Director », « Officer »). Les
   déclarants seulement « TenPercentOwner » ou « Other » (fonds, holdings) sont écartés : ils relieraient des
   centaines d'entreprises sans qu'une personne siège dans les deux.
2. donnees/derive/insiders_transactions.parquet : achats (P) et ventes (S) sur le marché libre, actions ordinaires
   (table NONDERIV_TRANS), par dépôt : (cik_emetteur, acc, depot, date_transaction, code, valeur, cik_personnes).
   Les autres codes (attributions A, exercices M, impôts F, dons G…) ne disent rien de l'opinion du dirigeant
   (Lakonishok & Lee 2001 ; Cohen, Malloy & Pomorski 2012).
Datation : la date de DÉPÔT (FILING_DATE), seule connue du marché ; la date de transaction n'est gardée que pour le
contrôle. Journal : resultats/journaux/extraire_insiders.log
"""
import glob
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402


def ciks_panneau():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    s = pd.read_csv(chemin("donnees", "derive", "sorties_index.csv"))
    c = set(u["cik"].dropna().astype(int)) | set(s["cik"].dropna().astype(int))
    from ig.donnees import predecesseurs
    for r in predecesseurs.charger().itertuples():
        if int(r.cik_nouveau) in c:
            c.add(int(r.cik_ancien))
    return c


def _lire(z, nom, cols):
    return pd.read_csv(z.open(nom), sep="\t", dtype=str, usecols=cols, quoting=3, on_bad_lines="skip")


def trimestre(chemin_zip, ciks):
    """Un fichier trimestriel → (rôles, transactions) restreints aux émetteurs voulus."""
    with zipfile.ZipFile(chemin_zip) as z:
        s = _lire(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        s["cik_emetteur"] = pd.to_numeric(s["ISSUERCIK"], errors="coerce")
        s = s[s["cik_emetteur"].isin(ciks)].copy()
        s["depot"] = pd.to_datetime(s["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
        s = s.dropna(subset=["depot"])
        r = _lire(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        t = _lire(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                            "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
    r = r[r["ACCESSION_NUMBER"].isin(s["ACCESSION_NUMBER"])].copy()
    rel = r["RPTOWNER_RELATIONSHIP"].fillna("")
    r["administrateur"] = rel.str.contains("Director")
    r["dirigeant"] = rel.str.contains("Officer")
    r["cik_personne"] = pd.to_numeric(r["RPTOWNERCIK"], errors="coerce")
    r = r[(r["administrateur"] | r["dirigeant"]) & r["cik_personne"].notna()]
    roles = r.merge(s[["ACCESSION_NUMBER", "cik_emetteur", "depot"]], on="ACCESSION_NUMBER")
    roles = roles[["cik_emetteur", "cik_personne", "depot", "administrateur", "dirigeant"]].drop_duplicates()
    # transactions sur le marché libre : P = achat (acquisition), S = vente (cession)
    t = t[t["ACCESSION_NUMBER"].isin(s["ACCESSION_NUMBER"]) & t["TRANS_CODE"].isin(["P", "S"])].copy()
    t = t[((t["TRANS_CODE"] == "P") & (t["TRANS_ACQUIRED_DISP_CD"] == "A"))
          | ((t["TRANS_CODE"] == "S") & (t["TRANS_ACQUIRED_DISP_CD"] == "D"))]
    t["valeur"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce") * pd.to_numeric(t["TRANS_PRICEPERSHARE"],
                                                                                    errors="coerce")
    t = t[np.isfinite(t["valeur"]) & (t["valeur"] > 0)]
    t["date_transaction"] = pd.to_datetime(t["TRANS_DATE"], format="%d-%b-%Y", errors="coerce")
    tr = (t.groupby(["ACCESSION_NUMBER", "TRANS_CODE"], as_index=False)
          .agg(valeur=("valeur", "sum"), date_transaction=("date_transaction", "min")))
    pers = r.groupby("ACCESSION_NUMBER")["cik_personne"].apply(lambda x: sorted(set(x.astype(int)))).rename(
        "cik_personnes")
    tr = tr.merge(s[["ACCESSION_NUMBER", "cik_emetteur", "depot"]], on="ACCESSION_NUMBER").merge(
        pers, left_on="ACCESSION_NUMBER", right_index=True, how="inner")
    tr = tr.rename(columns={"ACCESSION_NUMBER": "acc", "TRANS_CODE": "code"})
    return roles, tr[["cik_emetteur", "acc", "depot", "date_transaction", "code", "valeur", "cik_personnes"]]


def main():
    ciks = ciks_panneau()
    fichiers = sorted(glob.glob(chemin("donnees", "brut", "sec_insiders", "*_form345.zip")))
    R, T = [], []
    for f in fichiers:
        ro, tr = trimestre(f, ciks)
        R.append(ro)
        T.append(tr)
        print("%s : %d rôles, %d dépôts avec achat ou vente" % (os.path.basename(f)[:6], len(ro), len(tr)), flush=True)
    roles = pd.concat(R, ignore_index=True).drop_duplicates()
    trans = pd.concat(T, ignore_index=True).drop_duplicates(["acc", "code"])
    roles.to_parquet(chemin("donnees", "derive", "insiders_roles.parquet"), index=False)
    trans.to_parquet(chemin("donnees", "derive", "insiders_transactions.parquet"), index=False)
    print("total : %d rôles (%d émetteurs, %d personnes) ; %d dépôts (achats %d, ventes %d) ; %d fichiers"
          % (len(roles), roles["cik_emetteur"].nunique(), roles["cik_personne"].nunique(), len(trans),
             (trans["code"] == "P").sum(), (trans["code"] == "S").sum(), len(fichiers)), flush=True)


if __name__ == "__main__":
    main()
