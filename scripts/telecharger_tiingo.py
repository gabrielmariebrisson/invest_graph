"""Cours quotidiens Tiingo des anciens membres du S&P 500 absents de Yahoo (biais du survivant, DEC-33).

Clé : variable TIINGO_API_KEY, ou fichier ~/.config/invest_graphe/tiingo_key (jamais affichée ni journalisée).
Offre gratuite : 50 requêtes par heure, 1 000 par jour, 500 symboles par mois → une requête toutes les 75 s
(environ 3 h 30 pour ~150 symboles). Reprise possible : un symbole déjà téléchargé n'est pas redemandé.

Sortie : donnees/brut/prix_tiingo/<SYMBOLE>.parquet (date, open, high, low, close, volume, adjOpen, adjClose,
divCash, splitFactor), plus journal.jsonl (symbole, lignes, dates, sans la clé).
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

DOSSIER = chemin("donnees", "brut", "prix_tiingo")
PAUSE = 75.0


def cle():
    k = os.environ.get("TIINGO_API_KEY")
    p = os.path.expanduser("~/.config/invest_graphe/tiingo_key")
    if not k and os.path.exists(p):
        k = open(p).read().strip()
    if not k:
        sys.exit("Clé Tiingo introuvable : TIINGO_API_KEY ou ~/.config/invest_graphe/tiingo_key")
    return k


def a_telecharger():
    """Symboles membres du S&P 500 sans cours Yahoo, présents dans la liste Tiingo (dates qui recouvrent)."""
    u = pd.read_parquet(chemin("donnees", "derive", "univers_symboles.parquet"))
    m = u[u["mode"].isin(["sans_cours"])].copy()
    t = pd.read_csv(chemin("donnees", "brut", "tiingo", "supported_tickers.zip"))
    t = t[(t["assetType"] == "Stock") & (t["priceCurrency"] == "USD")]
    t["tk"] = t["ticker"].str.upper()
    # symbole suffixé « AGN-201503 » : on cherche la base (AGN) ; la date de recouvrement écarte le repreneur
    from ig.donnees.univers import base_symbole
    m["tk"] = m["symbole"].map(base_symbole).str.replace(".", "-").str.upper()
    # base reprise par une société encore cotée (CB-201601 → CB = Chubb Ltd, ex-ACE) : la série Tiingo de la base
    # est celle du repreneur, pas de l'ancienne société → exclue
    actuels = set(u.loc[u["mode"] == "actuel", "symbole"].str.replace(".", "-").str.upper())
    suff = m["symbole"] != m["symbole"].map(base_symbole)
    m = m[~(suff & m["tk"].isin(actuels))]
    j = m.merge(t, on="tk")
    j["startDate"] = pd.to_datetime(j["startDate"], errors="coerce")
    j["endDate"] = pd.to_datetime(j["endDate"], errors="coerce")
    # au moins un recouvrement avec la période d'appartenance à l'indice
    j = j[(j["startDate"] <= j["dernier"]) & (j["endDate"] >= j["premier"])]
    return sorted(set(j["ticker"]))


def main():
    k = cle()
    os.makedirs(DOSSIER, exist_ok=True)
    liste = a_telecharger()
    reste = [s for s in liste if not os.path.exists(os.path.join(DOSSIER, s.upper() + ".parquet"))]
    print("%d symboles, %d restants (~%.1f h)" % (len(liste), len(reste), len(reste) * PAUSE / 3600), flush=True)
    for n, s in enumerate(reste):
        url = "https://api.tiingo.com/tiingo/daily/%s/prices" % s
        r = requests.get(url, params={"startDate": "1995-01-01"}, headers={"Authorization": "Token " + k}, timeout=60)
        info = {"quand": datetime.now(timezone.utc).isoformat(), "symbole": s, "statut": r.status_code}
        if r.status_code == 200 and r.json():
            d = pd.DataFrame(r.json())
            d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
            d.to_parquet(os.path.join(DOSSIER, s.upper() + ".parquet"))
            info.update({"lignes": len(d), "debut": str(d["date"].min().date()), "fin": str(d["date"].max().date())})
        elif r.status_code == 429:
            print("  limite atteinte : pause d'une heure", flush=True)
            time.sleep(3600)
        with open(os.path.join(DOSSIER, "journal.jsonl"), "a") as f:
            f.write(json.dumps(info) + "\n")
        print("  %d/%d %s %s" % (n + 1, len(reste), s, info.get("lignes", info["statut"])), flush=True)
        time.sleep(PAUSE)


if __name__ == "__main__":
    main()
