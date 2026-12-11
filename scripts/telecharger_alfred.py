"""Millésimes ALFRED (FRED tel que publié à chaque date) des séries macro révisées → donnees/brut/alfred/.

Chaque ligne : date d'observation, valeur, realtime_start (date à laquelle cette valeur est devenue publique),
realtime_end. Pour la décision du mois m, on prend la valeur dont realtime_start ≤ date de décision < realtime_end.
Les séries de marché (taux, pétrole, devises, VIX) ne sont pas révisées : la série FRED simple suffit (donnees/brut/fred).
Clé : ~/.config/invest_graphe/fred_key (jamais affichée).
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402

REVISEES = ["CPIAUCSL", "PCEPILFE", "UNRATE", "PAYEMS", "INDPRO", "GDPC1", "AHETPI", "UMCSENT", "NFCI", "M2SL",
            "HOUST", "ICSA", "RSAFS", "PPIACO", "GFDEGDQ188S", "FGEXPND"]
URL = "https://api.stlouisfed.org/fred/series/observations"


def main():
    k = open(os.path.expanduser("~/.config/invest_graphe/fred_key")).read().strip()
    dest = chemin("donnees", "brut", "alfred")
    os.makedirs(dest, exist_ok=True)
    for s in REVISEES:
        f = os.path.join(dest, s + ".parquet")
        if os.path.exists(f):
            continue
        lignes, off = [], 0
        while True:
            r = requests.get(URL, params={"series_id": s, "api_key": k, "file_type": "json",
                                          "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
                                          "limit": 100000, "offset": off}, timeout=120)
            if r.status_code != 200:
                print("  %s : HTTP %d" % (s, r.status_code), flush=True)
                break
            j = r.json()
            obs = j.get("observations", [])
            lignes += obs
            if off + len(obs) >= int(j.get("count", 0)) or not obs:
                break
            off += len(obs)
            time.sleep(0.6)
        if lignes:
            d = pd.DataFrame(lignes)
            d["valeur"] = pd.to_numeric(d["value"], errors="coerce")
            d = d.drop(columns=["value"])
            d.to_parquet(f)
            with open(os.path.join(dest, "journal.jsonl"), "a") as g:
                g.write(json.dumps({"quand": datetime.now(timezone.utc).isoformat(), "serie": s,
                                    "lignes": len(d), "millesimes": int(d["realtime_start"].nunique())}) + "\n")
            print("  %s : %d lignes, %d millésimes" % (s, len(d), d["realtime_start"].nunique()), flush=True)
        time.sleep(0.6)


if __name__ == "__main__":
    main()
