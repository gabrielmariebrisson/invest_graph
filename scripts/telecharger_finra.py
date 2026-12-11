"""Données FINRA de ventes à découvert (gratuites) → donnees/brut/finra/.

1. Volumes quotidiens de ventes à découvert (Reg SHO), août 2009 → aujourd'hui : fichier consolidé CNMS quand il
   existe, sinon les fichiers par plateforme (FNSQ, FNYX, FNRA). Attention : seuls les échanges déclarés à FINRA
   (hors des bourses elles-mêmes) sont couverts ; c'est une mesure partielle de la vente à découvert.
   → short_volume/<année>.parquet (date, symbole, short, short_exempt, total, marche, source)
2. Positions courtes (short interest), deux fois par mois, décembre 2017 → aujourd'hui, API publique sans clé.
   Publiées environ 8 jours ouvrés après la date de règlement : utiliser la date de publication, pas la date
   de règlement (look-ahead).
   → short_interest/<date de règlement>.parquet
Reprise possible : une année ou une date déjà présente n'est pas retéléchargée (sauf l'année en cours).
"""
import io
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import charger_config, chemin  # noqa: E402

BASE = chemin("donnees", "brut", "finra")
S = requests.Session()
S.headers["User-Agent"] = charger_config()["donnees"]["user_agent_sec"]
CDN = "https://cdn.finra.org/equity/regsho/daily/%sshvol%s.txt"
API = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"


def journal(info):
    with open(os.path.join(BASE, "journal.jsonl"), "a") as f:
        f.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), **info}) + "\n")


def lire(url):
    for essai in range(3):
        try:
            r = S.get(url, timeout=60)
            if r.status_code != 200 or len(r.content) < 200:
                return None
            d = pd.read_csv(io.StringIO(r.text), sep="|", dtype={"Symbol": str})
            return d[d["Date"].astype(str).str.fullmatch(r"\d{8}")]   # retire la ligne de total finale
        except Exception:  # pragma: no cover - réseau
            time.sleep(3 * (essai + 1))
    return None


def volumes():
    os.makedirs(os.path.join(BASE, "short_volume"), exist_ok=True)
    aujourd_hui = pd.Timestamp.today().normalize()
    for annee in range(2009, aujourd_hui.year + 1):
        dest = os.path.join(BASE, "short_volume", "%d.parquet" % annee)
        if os.path.exists(dest) and annee < aujourd_hui.year:
            continue
        jours = pd.bdate_range(max(pd.Timestamp("%d-08-01" % annee) if annee == 2009 else pd.Timestamp("%d-01-01" % annee),
                                   pd.Timestamp("2009-08-01")), min(pd.Timestamp("%d-12-31" % annee), aujourd_hui))
        morceaux = []
        for j in jours:
            ds = j.strftime("%Y%m%d")
            d = lire(CDN % ("CNMS", ds))
            if d is not None:
                d["source"] = "CNMS"
                morceaux.append(d)
            else:
                for f in ("FNSQ", "FNYX", "FNRA", "FNQC"):
                    x = lire(CDN % (f, ds))
                    if x is not None:
                        x["source"] = f
                        morceaux.append(x)
            time.sleep(0.05)
        if not morceaux:
            continue
        df = pd.concat(morceaux, ignore_index=True)
        df = df.rename(columns={"Date": "date", "Symbol": "symbole", "ShortVolume": "short",
                                "ShortExemptVolume": "short_exempt", "TotalVolume": "total", "Market": "marche"})
        df["date"] = pd.to_datetime(df["date"].astype(str))
        df.to_parquet(dest)
        journal({"jeu": "short_volume", "annee": annee, "lignes": len(df), "jours": int(df["date"].nunique())})
        print("  volumes %d : %d lignes, %d jours" % (annee, len(df), df["date"].nunique()), flush=True)


def positions():
    os.makedirs(os.path.join(BASE, "short_interest"), exist_ok=True)
    ent = {"Content-Type": "application/json", "Accept": "application/json"}
    dates = S.post(API, headers=ent, json={"limit": 5000, "fields": ["settlementDate"], "compareFilters": [
        {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": "IBM"}]}, timeout=60).json()
    dates = sorted({x["settlementDate"] for x in dates})
    for d in dates:
        dest = os.path.join(BASE, "short_interest", d + ".parquet")
        if os.path.exists(dest):
            continue
        lignes, off = [], 0
        while True:
            r = S.post(API, headers=ent, json={"limit": 5000, "offset": off, "compareFilters": [
                {"compareType": "EQUAL", "fieldName": "settlementDate", "fieldValue": d}]}, timeout=120)
            x = r.json() if r.status_code == 200 else []
            lignes += x
            if len(x) < 5000:
                break
            off += 5000
            time.sleep(0.2)
        if lignes:
            pd.DataFrame(lignes).to_parquet(dest)
            journal({"jeu": "short_interest", "date": d, "lignes": len(lignes)})
            print("  positions %s : %d lignes" % (d, len(lignes)), flush=True)
        time.sleep(0.2)


if __name__ == "__main__":
    os.makedirs(BASE, exist_ok=True)
    positions()
    volumes()
