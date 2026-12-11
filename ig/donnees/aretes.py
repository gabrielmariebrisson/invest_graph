"""Arêtes supplémentaires du graphe mensuel (09 §4, 03 T-09 et T-10), toutes point-in-time.

- concurrents (TNIC-3, Hoberg-Phillips) : paires de GVKEY par année d'exercice y, score de similarité des
  descriptions de produits des 10-K. GVKEY → CIK par farr::gvkey_ciks (dates de validité). L'année y n'est utilisée
  qu'à partir du 1er juillet y+1 (10-K de l'exercice y déposés). Données disponibles jusqu'en 2023.
- technologie (KPSS) : pour chaque société, vecteur des classes CPC (4 caractères) des brevets DÉLIVRÉS dans les
  5 ans précédant la fin de l'année précédente ; similarité cosinus entre sociétés (Lee et al. 2019).
  PERMNO → entité du panneau par donnees/derive/permno_ticker.csv.
Chaque fonction renvoie, pour chaque mois, des listes de k voisins (indices du panneau) et leurs poids.
"""
from __future__ import annotations

import contextlib
import subprocess
import zipfile

import numpy as np
import pandas as pd

from ig import chemin


def tnic_paires(ciks_voulus):
    """DataFrame (annee, cik1, cik2, score) restreint aux CIK voulus."""
    lien = pd.read_csv(chemin("donnees", "brut", "farr", "gvkey_ciks.csv"), dtype={"gvkey": str})
    lien["gvkey"] = lien["gvkey"].astype(int)
    lien = lien[lien["cik"].isin(ciks_voulus)].drop_duplicates(["gvkey", "cik"])
    g2c = lien.groupby("gvkey")["cik"].first().to_dict()            # un GVKEY → un CIK (classe principale)
    gv = set(g2c)
    morceaux = []
    with zipfile.ZipFile(chemin("donnees", "brut", "hoberg_phillips", "tnic3_data.zip")) as z:
        with z.open("tnic3_data.txt") as f:
            for d in pd.read_csv(f, sep="\t", chunksize=2_000_000):
                d = d[d["gvkey1"].isin(gv) & d["gvkey2"].isin(gv)]
                if len(d):
                    morceaux.append(d)
    d = pd.concat(morceaux)
    d["cik1"] = d["gvkey1"].map(g2c)
    d["cik2"] = d["gvkey2"].map(g2c)
    d = d[(d["cik1"] != d["cik2"]) & d["score"].notna()]          # le fichier contient des lignes « soi-même »
    return d.rename(columns={"year": "annee"})[["annee", "cik1", "cik2", "score"]]


@contextlib.contextmanager
def _ouvrir_zip(chemin_zip):
    """Premier fichier d'une archive, en flux binaire. Deflate64 (VTNIC) n'est pas lu par zipfile : repli sur
    « unzip -p » (Info-ZIP, présent sur macOS), sans décompresser sur le disque."""
    with zipfile.ZipFile(chemin_zip) as z:
        info = [i for i in z.infolist() if not i.filename.endswith("/")][0]
        if info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            with z.open(info) as f:
                yield f
            return
    pr = subprocess.Popen(["unzip", "-p", chemin_zip, info.filename], stdout=subprocess.PIPE)
    try:
        yield pr.stdout
    finally:
        pr.stdout.close()
        pr.kill()
        pr.wait()


def vtnic_paires(ciks_voulus, chemin_zip=None, lien=None):
    """VTNIC 10 % (Fresard, Hoberg & Phillips 2020) → DataFrame (annee, cik_amont, cik_aval, score), restreint aux CIK
    voulus. Ligne (gvkey1, gvkey2, score) : potentiel de gvkey1 EN AMONT de gvkey2 (orienté) ; lignes « soi-même »
    retirées (note technique 3). Colonnes et séparateur lus dans l'en-tête du fichier."""
    if lien is None:
        lien = pd.read_csv(chemin("donnees", "brut", "farr", "gvkey_ciks.csv"), dtype={"gvkey": str})
    lien = lien.copy()
    lien["gvkey"] = lien["gvkey"].astype(int)
    lien = lien[lien["cik"].isin(ciks_voulus)].drop_duplicates(["gvkey", "cik"])
    g2c = lien.groupby("gvkey")["cik"].first().to_dict()
    gv = set(g2c)
    chemin_zip = chemin_zip or chemin("donnees", "brut", "hoberg_phillips", "VertNetwork_10gran.zip")
    morceaux = []
    with _ouvrir_zip(chemin_zip) as f:
        tete = f.readline().decode("latin-1")
    sep = "\t" if "\t" in tete else ("," if "," in tete else r"\s+")
    cols = [c.strip().lower() for c in pd.Series(tete.strip()).str.split(sep, regex=sep == r"\s+").iloc[0]]
    c_sc = [c for c in cols if c not in ("gvkey1", "gvkey2", "year")]
    assert {"gvkey1", "gvkey2", "year"} <= set(cols) and len(c_sc) == 1, cols
    with _ouvrir_zip(chemin_zip) as f:
        for d in pd.read_csv(f, sep=sep, chunksize=5_000_000, engine="python" if sep == r"\s+" else "c"):
            d.columns = cols
            d = d[d["gvkey1"].isin(gv) & d["gvkey2"].isin(gv) & (d["gvkey1"] != d["gvkey2"])]
            if len(d):
                morceaux.append(d)
    if not morceaux:
        return pd.DataFrame(columns=["annee", "cik_amont", "cik_aval", "score"])
    d = pd.concat(morceaux)
    d["cik_amont"] = d["gvkey1"].map(g2c)
    d["cik_aval"] = d["gvkey2"].map(g2c)
    d = d[(d["cik_amont"] != d["cik_aval"]) & d[c_sc[0]].notna()]
    return d.rename(columns={"year": "annee", c_sc[0]: "score"})[["annee", "cik_amont", "cik_aval", "score"]]


def kpss_vecteurs(permnos):
    """DataFrame (permno, annee_fin, cpc, n) : nombre de brevets délivrés par classe CPC sur [annee_fin − 4, annee_fin]."""
    p = pd.read_csv(zipfile.ZipFile(chemin("donnees", "brut", "kpss", "KPSS_2025.zip")).open(
        zipfile.ZipFile(chemin("donnees", "brut", "kpss", "KPSS_2025.zip")).namelist()[0]),
        usecols=["patent_num", "permno", "issue_date"])
    p = p[p["permno"].isin(permnos)]
    p["annee"] = (p["issue_date"] // 10000).astype(int)
    p = p[p["annee"] >= 1993]
    zc = zipfile.ZipFile(chemin("donnees", "brut", "kpss", "Match_patent_cpc_2025.zip"))
    morceaux = []
    for c in pd.read_csv(zc.open(zc.namelist()[0]), chunksize=2_000_000):
        c = c[c["patent_num"].isin(set(p["patent_num"]))]
        if len(c):
            c["cpc"] = c["cpc"].astype(str).str.split(";").str[0].str[:4]   # classe principale, 4 caractères
            morceaux.append(c[["patent_num", "cpc"]])
    c = pd.concat(morceaux)
    p = p.merge(c, on="patent_num")
    out = []
    for fin in range(1998, p["annee"].max() + 1):
        q = p[(p["annee"] > fin - 5) & (p["annee"] <= fin)]
        g = q.groupby(["permno", "cpc"]).size().rename("n").reset_index()
        g["annee_fin"] = fin
        out.append(g)
    return pd.concat(out, ignore_index=True)


def topk(sim, dispo, k):
    """sim [N,N] (NaN = absent) → voisins [N,k] (−1 si aucun) et poids [N,k], parmi les disponibles."""
    s = np.where(dispo[None, :] & dispo[:, None], np.nan_to_num(sim, nan=-np.inf), -np.inf)
    np.fill_diagonal(s, -np.inf)
    idx = np.argsort(-s, 1)[:, :k]
    w = np.take_along_axis(s, idx, 1)
    vois = np.where(np.isfinite(w), idx, -1).astype(np.int32)
    return vois, np.where(np.isfinite(w), w, 0.0).astype(np.float32)
