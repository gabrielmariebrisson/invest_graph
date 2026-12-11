"""En-têtes des 10-K (SRAF, Loughran-McDonald) : code SIC et adresse du siège, DATÉS par le dépôt (D3, DEC-67).

- secteur(cik, date) : dernier code SIC déclaré dans un 10-K déposé avant la date → 49 secteurs Fama-French ;
- siège(cik, date) : ville, État et code postal du dernier 10-K déposé avant la date (arête « géographie »,
  Parsons et al. : l'adresse actuelle introduirait le futur).
"""
from __future__ import annotations

import os
import re
import zipfile

import numpy as np
import pandas as pd

from ig import chemin

SRAF = chemin("donnees", "brut", "sraf", "LoughranMcDonald_10-K_HeaderData_1993-2025.csv")
SORTIE = chemin("donnees", "derive", "entetes.parquet")


def construire(ciks):
    cols = ["filing_firm_cik", "filing_date", "cd_central_index_key", "cd_standard_industrial_classification", "ba_city",
            "ba_state", "ba_zip"]
    morceaux = []
    for d in pd.read_csv(SRAF, usecols=cols, dtype=str, chunksize=200_000):
        d["cik"] = pd.to_numeric(d["filing_firm_cik"], errors="coerce")
        morceaux.append(d[d["cik"].isin(ciks)])
    d = pd.concat(morceaux)
    # 10-K COMBINÉ (Southern Company + Alabama Power + Mississippi Power + Southern Company Gas…) : une ligne par
    # société déclarante, toutes rangées sous le CIK du dépôt ; on garde le bloc de la société ELLE-MÊME (Gulfport et
    # SIC 4924 du gaz étaient pris pour Southern ; section C, 08/12/2026), la première ligne s'il n'y en a pas
    d["bloc"] = pd.to_numeric(d["cd_central_index_key"], errors="coerce")
    d["_soi"] = (d["bloc"] == d["cik"]).astype(int)
    d = d.sort_values("_soi", ascending=False, kind="stable").drop_duplicates(["cik", "filing_date"], keep="first")
    d["date"] = pd.to_datetime(d["filing_date"], format="%Y%m%d", errors="coerce")
    d["sic"] = pd.to_numeric(d["cd_standard_industrial_classification"].str.extract(r"(\d{4})")[0], errors="coerce")
    d["ville"] = d["ba_city"].str.upper().str.strip()
    d["etat"] = d["ba_state"].str.upper().str.strip()
    d["cp"] = d["ba_zip"].str.strip().str[:5]          # SRAF : 3 espaces devant (DEC-82)
    out = d.dropna(subset=["date"])[["cik", "date", "sic", "ville", "etat", "cp"]].sort_values(["cik", "date"])
    out["cik"] = out["cik"].astype(int)
    # au-delà de la fin de SRAF : dépôts SEC (sub.txt) ; avant, SRAF reste la référence
    sec_ = depots_sec(set(ciks))
    fin_sraf = out["date"].max()
    out = pd.concat([out, sec_[sec_["date"] > fin_sraf]], ignore_index=True).sort_values(["cik", "date"])
    out.to_parquet(SORTIE)
    return out


def ff49():
    """Table SIC → secteur Fama-French 49 (numéro 1 à 49, 0 = non classé)."""
    return ff_table(49)


def ff_table(n_sect):
    """Table SIC → secteur Fama-French à `n_sect` classes (12 ou 49)."""
    f = chemin("donnees", "brut", "french", "Siccodes%d.zip" % n_sect)
    txt = zipfile.ZipFile(f).read(zipfile.ZipFile(f).namelist()[0]).decode("latin-1")
    table, num = [], None
    for ligne in txt.splitlines():
        m = re.match(r"^\s*(\d+)\s+\S+", ligne)
        if m and not re.match(r"^\s*\d{4}-\d{4}", ligne):
            num = int(m.group(1))
            continue
        r = re.match(r"^\s*(\d{4})-(\d{4})", ligne)
        if r and num:
            table.append((int(r.group(1)), int(r.group(2)), num))
    return table


def sic_vers_ff49(sic, table=None):
    table = table or ff49()
    if sic is None or not np.isfinite(sic):
        return 0
    for a, b, n in table:
        if a <= sic <= b:
            return n
    return 48 if 4900 <= sic <= 4999 else 49     # « Other » (49) par défaut, comme French


def depots_sec(ciks):
    """Mêmes champs (cik, date, sic, ville, état, code postal) tirés des jeux SEC « états financiers » (sub.txt,
    2009 → aujourd'hui), datés par le dépôt 10-K : prolonge SRAF au-delà de 2025 (audit D2)."""
    import glob
    out = []
    for f in sorted(glob.glob(chemin("donnees", "brut", "sec_etats_financiers", "*.zip"))):
        try:
            z = zipfile.ZipFile(f)
            n = [x for x in z.namelist() if x.endswith("sub.txt") or x.endswith("sub.tsv")][0]
            d = pd.read_csv(z.open(n), sep="\t", dtype=str, usecols=["cik", "sic", "cityba", "stprba", "zipba", "form",
                                                                      "filed"], on_bad_lines="skip")
        except Exception:  # archive abîmée : on continue
            continue
        d = d[d["form"].isin(["10-K", "10-K/A", "10-KT"])]
        d["cik"] = pd.to_numeric(d["cik"], errors="coerce")
        out.append(d[d["cik"].isin(ciks)])
    if not out:
        return pd.DataFrame(columns=["cik", "date", "sic", "ville", "etat", "cp"])
    d = pd.concat(out)
    d["date"] = pd.to_datetime(d["filed"], format="%Y%m%d", errors="coerce")
    d["sic"] = pd.to_numeric(d["sic"], errors="coerce")
    d["ville"] = d["cityba"].str.upper().str.strip()
    d["etat"] = d["stprba"].str.upper().str.strip()
    d["cp"] = d["zipba"].str.strip().str[:5]
    d = d.dropna(subset=["date"])[["cik", "date", "sic", "ville", "etat", "cp"]]
    d["cik"] = d["cik"].astype(int)
    return d


def cp5(x):
    """Code postal à 5 chiffres (zéro initial rétabli : 7102 → 07102, 7102.0 → 07102) ; None si absent."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    s = str(x).strip().split(".")[0].split("-")[0]
    return s.zfill(5) if s.isdigit() else None


def metro_de_cp():
    """Code postal (5 chiffres) → zone métropolitaine ou micropolitaine (CBSA 2023), DEC-82 étape 7 : code postal →
    comté portant la plus grande surface du code postal (Census, ZCTA 2020) → CBSA (Census, délimitation 2023).
    Géographie, pas une prévision : table fixe appliquée au code postal DATÉ du siège."""
    zc = chemin("donnees", "brut", "census", "zcta_comte_2020.txt")
    cb = chemin("donnees", "brut", "census", "cbsa_2023.xlsx")
    if not (os.path.exists(zc) and os.path.exists(cb)):
        return {}
    z = pd.read_csv(zc, sep="|", dtype=str, usecols=["GEOID_ZCTA5_20", "GEOID_COUNTY_20", "AREALAND_PART"])
    z = z.dropna(subset=["GEOID_ZCTA5_20"])
    z["s"] = pd.to_numeric(z["AREALAND_PART"], errors="coerce")
    z = z.sort_values("s").drop_duplicates("GEOID_ZCTA5_20", keep="last")
    c = pd.read_excel(cb, header=2, dtype=str).dropna(subset=["FIPS State Code", "FIPS County Code"])
    c["comte"] = c["FIPS State Code"].str.zfill(2) + c["FIPS County Code"].str.zfill(3)
    cbsa = dict(zip(c["comte"], c["CBSA Code"]))
    return {k: cbsa[v] for k, v in zip(z["GEOID_ZCTA5_20"], z["GEOID_COUNTY_20"]) if v in cbsa}


def connus_a(entetes, ciks, dates, avec_cp=False):
    """Pour chaque date de décision et chaque CIK : (sic, ville, état) du dernier 10-K déposé AVANT la date.
    Renvoie trois DataFrames [dates × ciks] (quatre avec avec_cp : code postal à 5 chiffres)."""
    dates = pd.DatetimeIndex(dates)
    e = entetes[entetes["cik"].isin(ciks)].sort_values("date")
    sic = pd.DataFrame(np.nan, index=dates, columns=ciks)
    ville = pd.DataFrame(None, index=dates, columns=ciks, dtype=object)
    etat = pd.DataFrame(None, index=dates, columns=ciks, dtype=object)
    cp = pd.DataFrame(None, index=dates, columns=ciks, dtype=object)
    for cik, g in e.groupby("cik"):
        pos = np.searchsorted(g["date"].values, dates.values, side="left") - 1
        ok = pos >= 0
        p = np.where(ok, pos, 0)
        s = g["sic"].ffill().values[p]
        sic.loc[ok, cik] = s[ok]
        ville.loc[ok, cik] = g["ville"].values[p][ok]
        etat.loc[ok, cik] = g["etat"].values[p][ok]
        if avec_cp:
            cp_v = np.array([cp5(x) for x in g["cp"]], dtype=object)
            cp.loc[ok, cik] = cp_v[p][ok]
    return (sic, ville, etat, cp) if avec_cp else (sic, ville, etat)
