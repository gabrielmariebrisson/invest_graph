"""Résultats trimestriels Alpha Vantage (EARNINGS) : BPA publié, consensus, surprise, date et heure de publication.

Sert à T-15 (surprise de résultats datée) et remplace en partie I/B/E/S pour les titres encore cotés (depuis 1996 pour
IBM ; les titres radiés ne sont pas couverts). Offre gratuite : ~25 requêtes par jour → par défaut 25 symboles par
lancement ; à relancer chaque jour (reprise automatique). Clé : ~/.config/invest_graphe/alphavantage_key.
Sortie : donnees/brut/alphavantage/<SYMBOLE>.json
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ig import chemin  # noqa: E402


def symboles():
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    u = u[u["mode"].isin(["actuel", "renomme"]) & u["yahoo"].notna()]
    # d'abord les membres présents pendant l'entraînement et la validation (dernier jour le plus ancien d'abord)
    u = u.sort_values(["premier", "dernier"])
    return list(dict.fromkeys(u["yahoo"].str.replace("-", ".")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    k = open(os.path.expanduser("~/.config/invest_graphe/alphavantage_key")).read().strip()
    dest = chemin("donnees", "brut", "alphavantage")
    os.makedirs(dest, exist_ok=True)
    reste = [s for s in symboles() if not os.path.exists(os.path.join(dest, s + ".json"))]
    print("%d symboles restants ; %d ce lancement" % (len(reste), min(a.n, len(reste))), flush=True)
    for s in reste[:a.n]:
        j = requests.get("https://www.alphavantage.co/query",
                         params={"function": "EARNINGS", "symbol": s, "apikey": k}, timeout=60).json()
        if "quarterlyEarnings" not in j:
            msg = " ".join(str(v) for v in j.values())[:160]
            print("  %s : pas de données (%s)" % (s, msg), flush=True)
            if "rate limit" in msg.lower() or "requests per day" in msg.lower() or "premium" in msg.lower():
                print("  quota du jour atteint : relancer demain", flush=True)
                break
            json.dump(j, open(os.path.join(dest, s + ".json"), "w"))
        else:
            json.dump(j, open(os.path.join(dest, s + ".json"), "w"))
            print("  %s : %d trimestres" % (s, len(j["quarterlyEarnings"])), flush=True)
        time.sleep(15)


if __name__ == "__main__":
    main()
