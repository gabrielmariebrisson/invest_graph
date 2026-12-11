"""T-16 « Actualités structurées » (DEC-69) : 8-K des membres du S&P 500 depuis 1999.

Phase A (immédiate, sans téléchargement) : index de tous les 8-K des CIK membres, pendant leur présence dans
l'indice (± 12 mois avant l'entrée), depuis submissions.zip : date et HEURE de dépôt (acceptanceDateTime), items.
C'est tout ce qu'il faut pour la couche 1 (déterministe) → donnees/derive/huit_k_index.parquet
Phase B (longue, reprise possible) : texte du document principal et des communiqués EX-99, débarrassé du HTML et
compressé → donnees/brut/sec_8k/<cik>/<numéro de dépôt>.txt.gz (couches 2 et 3).
Items importants (depuis août 2004) : on écarte les 8-K dont les items sont tous « administratifs » (5.03 statuts,
5.05 code éthique, 5.07 votes, 9.01 pièces seules). Avant août 2004 (ancienne numérotation), tout est gardé.
"""
import gzip
import html
import os
import re
import sys
import time
import zipfile

import orjson
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

CFG = charger_config()
S = requests.Session()
S.headers["User-Agent"] = CFG["donnees"]["user_agent_sec"]
DEST = chemin("donnees", "brut", "sec_8k")
ADMIN = {"5.03", "5.05", "5.07", "9.01"}


def fenetres():
    """CIK → liste de (début, fin) de présence dans l'indice (symboles actuels, renommés et radiés)."""
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    cik = u.set_index("symbole")["cik"].to_dict()
    sp = chemin("donnees", "derive", "sorties_index.csv")
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        for r in s.dropna(subset=["cik"]).itertuples():
            if pd.isna(cik.get(r.symbole)):
                cik[r.symbole] = r.cik
    out = {}
    for r in u.itertuples():
        c = cik.get(r.symbole)
        if pd.isna(c):
            continue
        out.setdefault(int(c), []).append((max(r.premier - pd.Timedelta(days=365), pd.Timestamp("1999-01-01")),
                                           r.dernier + pd.Timedelta(days=31)))
    return out


def phase_a():
    f = fenetres()
    z = zipfile.ZipFile(chemin(CFG["donnees"]["sec"], "submissions.zip"))
    noms = set(z.namelist())
    lignes = []
    for cik, fen in f.items():
        base = "CIK%010d" % cik
        if base + ".json" not in noms:
            continue
        d = orjson.loads(z.read(base + ".json"))
        blocs = [d.get("filings", {}).get("recent", {})]
        for x in d.get("filings", {}).get("files", []):
            if x["name"] in noms:
                blocs.append(orjson.loads(z.read(x["name"])))
        for b in blocs:
            n = len(b.get("form", []))
            for i in range(n):
                if b["form"][i] != "8-K":
                    continue
                dt = pd.Timestamp(b["filingDate"][i])
                if not any(a <= dt <= e for a, e in fen):
                    continue
                items = str(b.get("items", [""] * n)[i] or "")
                codes = {c.strip() for c in items.split(",") if c.strip()}
                if dt >= pd.Timestamp("2004-08-23") and codes and codes <= ADMIN:
                    continue
                lignes.append({"cik": cik, "date": b["filingDate"][i],
                               "acceptation": b.get("acceptanceDateTime", [""] * n)[i], "items": items,
                               "acc": b["accessionNumber"][i], "doc": b["primaryDocument"][i]})
    df = pd.DataFrame(lignes).drop_duplicates("acc").sort_values(["date", "cik"])
    df.to_parquet(chemin("donnees", "derive", "huit_k_index.parquet"))
    print("phase A : %d 8-K, %d sociétés, %s → %s" % (len(df), df["cik"].nunique(), df["date"].min(), df["date"].max()),
          flush=True)
    return df


def texte(contenu):
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", contenu)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = html.unescape(t)
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()


def obtenir(url):
    for essai in range(4):
        try:
            r = S.get(url, timeout=60)
            time.sleep(0.12)                      # ≤ 10 requêtes par seconde (politique de la SEC)
            return r
        except requests.RequestException:
            time.sleep(5 * (essai + 1))
    return None


def phase_b(df):
    os.makedirs(DEST, exist_ok=True)
    fait = 0
    for k, r in enumerate(df.itertuples()):
        dossier = os.path.join(DEST, str(r.cik))
        f = os.path.join(dossier, r.acc + ".txt.gz")
        if os.path.exists(f):
            continue
        acc = r.acc.replace("-", "")
        base = "https://www.sec.gov/Archives/edgar/data/%d/%s/" % (r.cik, acc)
        morceaux = []
        ix = obtenir(base + "index.json")
        docs = []
        if ix is not None and ix.status_code == 200:
            try:
                docs = [it["name"] for it in ix.json().get("directory", {}).get("item", [])]
            except ValueError:
                docs = []
        voulus = [r.doc] + [d for d in docs if re.search(r"ex-?99", d, re.I) and d.endswith((".htm", ".html", ".txt"))]
        for nom in dict.fromkeys(voulus):
            rr = obtenir(base + nom)
            if rr is not None and rr.status_code == 200:
                morceaux.append("=== %s ===\n%s" % (nom, texte(rr.text)))
        if morceaux:
            os.makedirs(dossier, exist_ok=True)
            with gzip.open(f, "wt", encoding="utf-8") as g:
                g.write("cik=%d acc=%s date=%s acceptation=%s items=%s\n" % (r.cik, r.acc, r.date, r.acceptation,
                                                                           r.items))
                g.write("\n".join(morceaux))
            fait += 1
        if k % 500 == 0:
            print("  phase B : %d / %d (%d écrits ce lancement)" % (k, len(df), fait), flush=True)


if __name__ == "__main__":
    df = phase_a()
    if "--index-seulement" not in sys.argv:
        phase_b(df)
