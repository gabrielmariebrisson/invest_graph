"""Inventaire récursif de donnees/brut : pour chaque groupe de fichiers (même motif de nom), taille, nombre de fichiers,
schéma (colonnes et types), nombre de lignes, plage de dates, exemples de valeurs. Les archives zip sont ouvertes
(membres tabulaires lus en tête). Lecture seule.

Sortie : donnees/derive/inventaire_sources.json (+ résumé à l'écran).
"""
import gzip
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

RACINE = chemin("donnees", "brut")
N_TETE = 2000
MOTS_DATE = re.compile(r"date|period|rdate|fdate|ddate|filed|year|^dt$|^d$|month|quarter|time|datadate|fyear", re.I)


def motif(chemin_rel):
    """Regroupe les fichiers homogènes : chiffres remplacés par #, dossiers par entreprise réduits à *."""
    parts = chemin_rel.split(os.sep)
    if len(parts) > 2:
        parts = [parts[0]] + ["*"] * (len(parts) - 2) + [parts[-1]]
    return re.sub(r"\d+", "#", os.sep.join(parts))


def plage_dates(df):
    out = {}
    for c in df.columns:
        if not MOTS_DATE.search(str(c)):
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        try:
            if pd.api.types.is_numeric_dtype(s) and s.between(18000101, 21001231).all():
                d = pd.to_datetime(s.astype("int64").astype(str), format="%Y%m%d", errors="coerce")
            else:
                d = pd.to_datetime(s.astype(str), errors="coerce", format="mixed")
            d = d.dropna()
            if len(d) > 0.5 * len(s):
                out[str(c)] = [str(d.min().date()), str(d.max().date())]
        except Exception:
            pass
    return out


def decrire_df(df, n_total=None):
    ex = {}
    for c in list(df.columns)[:400]:
        v = df[c].dropna()
        if len(v):
            x = v.iloc[0]
            ex[str(c)] = str(x)[:60]
    return {"colonnes": [str(c) for c in df.columns], "types": {str(c): str(t) for c, t in df.dtypes.items()},
            "lignes": n_total, "lignes_lues": len(df), "dates": plage_dates(df), "exemple": ex}


def lire_tabulaire(f, nom):
    n = nom.lower()
    sep = "\t" if n.endswith((".tsv", ".tab")) or n.endswith(".txt") else ","
    try:
        df = pd.read_csv(f, sep=sep, nrows=N_TETE, low_memory=False, encoding_errors="replace", on_bad_lines="skip")
        if df.shape[1] == 1 and sep == "\t":
            raise ValueError
    except Exception:
        try:
            f.seek(0)
        except Exception:
            return None
        df = pd.read_csv(f, sep=None, engine="python", nrows=N_TETE, encoding_errors="replace", on_bad_lines="skip")
    return df


def decrire_parquet(p):
    pf = pq.ParquetFile(p)
    df = pf.read_row_group(0).to_pandas().head(N_TETE) if pf.num_row_groups else pd.DataFrame()
    d = decrire_df(df, pf.metadata.num_rows)
    d["colonnes"] = pf.schema_arrow.names
    return d


def decrire_json(p, octets=None):
    b = octets if octets is not None else open(p, "rb").read(5_000_000)
    try:
        o = json.loads(b)
    except Exception:
        lignes = b.splitlines()[:50]
        cles = Counter()
        for l_ in lignes:
            try:
                cles.update(json.loads(l_).keys())
            except Exception:
                pass
        return {"format": "jsonl", "cles": dict(cles)}

    def struct(x, prof=0):
        if prof > 3:
            return type(x).__name__
        if isinstance(x, dict):
            return {k: struct(v, prof + 1) for k, v in list(x.items())[:40]}
        if isinstance(x, list):
            return [struct(x[0], prof + 1)] if x else []
        return type(x).__name__
    return {"format": "json", "structure": struct(o)}


def decrire_zip(p):
    z = zipfile.ZipFile(p)
    infos = z.infolist()
    membres = {}
    groupes = defaultdict(list)
    for i in infos:
        if not i.is_dir():
            groupes[re.sub(r"\d+", "#", i.filename)].append(i)
    for g, lst in list(groupes.items())[:30]:
        i = lst[0]
        n = i.filename.lower()
        d = {"fichiers": len(lst), "taille_mo": round(sum(x.file_size for x in lst) / 1e6, 1), "exemple": i.filename}
        try:
            if n.endswith((".csv", ".tsv", ".txt", ".tab")):
                with z.open(i) as f:
                    raw = io.BytesIO(f.read(30_000_000))
                df = lire_tabulaire(raw, n)
                if df is not None:
                    d.update(decrire_df(df))
            elif n.endswith(".json"):
                with z.open(i) as f:
                    d.update(decrire_json(None, f.read(5_000_000)))
            elif n.endswith(".parquet"):
                with z.open(i) as f:
                    d.update(decrire_parquet(io.BytesIO(f.read())))
        except Exception as e:
            d["erreur"] = str(e)[:200]
        membres[g] = d
    return {"format": "zip", "membres": membres, "n_membres": len(infos)}


def decrire_excel(p):
    out = {}
    x = pd.ExcelFile(p)
    for s in x.sheet_names[:12]:
        brut = x.parse(s, header=None, nrows=40)
        # première ligne avec au moins 3 cellules texte : en-tête
        h = 0
        for k in range(len(brut)):
            r = brut.iloc[k]
            if r.notna().sum() >= 3 and sum(isinstance(v, str) for v in r) >= 2:
                h = k
                break
        df = x.parse(s, header=h, nrows=N_TETE)
        out[s] = decrire_df(df)
    return {"format": "excel", "feuilles": out}


def decrire_texte(p, gz=False):
    o = gzip.open if gz else open
    with o(p, "rb") as f:
        b = f.read(6000).decode("latin-1", "replace")
    titre = re.search(r"<title>(.*?)</title>", b, re.I | re.S)
    entetes = re.findall(r"^(?:CONFORMED SUBMISSION TYPE|ITEM INFORMATION|FILED AS OF DATE|CONFORMED PERIOD OF REPORT|"
                         r"COMPANY CONFORMED NAME|STANDARD INDUSTRIAL CLASSIFICATION)[^\n]*", b, re.M)
    return {"format": "texte", "titre": titre.group(1).strip()[:150] if titre else None,
            "entetes_sec": entetes[:12], "debut": b[:300]}


def decrire(p):
    n = p.lower()
    if n.endswith(".parquet"):
        return decrire_parquet(p)
    if n.endswith(".zip"):
        return decrire_zip(p)
    if n.endswith((".csv", ".tsv", ".tab")):
        df = lire_tabulaire(open(p, "rb"), n)
        with open(p, "rb") as f:
            total = sum(1 for _ in f) - 1
        return decrire_df(df, total)
    if n.endswith((".json", ".jsonl")):
        return decrire_json(p)
    if n.endswith((".xlsx", ".xls")):
        return decrire_excel(p)
    if n.endswith(".gz"):
        return decrire_texte(p, gz=True)
    if n.endswith((".htm", ".html", ".txt", ".md", ".xml")):
        return decrire_texte(p)
    return {"format": n.rsplit(".", 1)[-1]}


def main():
    groupes = defaultdict(list)
    for d, _, fs in os.walk(RACINE):
        for f in fs:
            if f.startswith("."):
                continue
            p = os.path.join(d, f)
            groupes[motif(os.path.relpath(p, RACINE))].append(p)
    inv = {}
    for g in sorted(groupes):
        lst = sorted(groupes[g])
        taille = sum(os.path.getsize(x) for x in lst)
        e = {"fichiers": len(lst), "taille_mo": round(taille / 1e6, 1), "exemple": os.path.relpath(lst[-1], RACINE)}
        try:
            e.update(decrire(lst[-1]))          # le plus récent (noms datés triés)
        except Exception as ex:
            e["erreur"] = str(ex)[:300]
        inv[g] = e
        print("%-70s %5d fichiers %9.1f Mo  %s" % (g[:70], len(lst), taille / 1e6,
                                                  (", ".join(e.get("colonnes", [])[:8]) or e.get("format", ""))[:90]),
              flush=True)
    with open(chemin("donnees", "derive", "inventaire_sources.json"), "w") as f:
        json.dump(inv, f, indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
